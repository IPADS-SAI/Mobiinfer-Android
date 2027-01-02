#include "moss_audio_codec.h"
#include "moss_local_depth.h"
#include "moss_tts_runtime.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"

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
using moss_tts::MossLocalDepth;
using moss_tts::MossLocalDepthConfig;
using moss_tts::MossLocalDepthParams;
using moss_tts::MossTtsPromptMode;
using moss_tts::MossTtsPromptRequest;
using moss_tts::MossTtsRuntime;
using moss_tts::MossTtsRuntimeParams;
using moss_tts::MossTtsSamplingParams;
using moss_tts::MossTtsSynthesisResult;

#define CHECK(cond, msg)                                                                              \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
            return false;                                                                             \
        }                                                                                             \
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

std::string make_temp_path(const std::string & tag, const std::string & ext) {
    static uint64_t seq = 0;
    ++seq;
    const auto dir = std::filesystem::temp_directory_path();
    return (dir / ("test_moss_tts_forward_" + tag + "_" + std::to_string(seq) + ext)).string();
}

struct Metrics {
    double cosine       = 0.0;
    double max_abs_diff = 0.0;
    double rmse         = 0.0;
};

Metrics compute_metrics(const float * a, const float * b, size_t n) {
    Metrics m;
    if (a == nullptr || b == nullptr || n == 0) {
        m.max_abs_diff = std::numeric_limits<double>::infinity();
        return m;
    }
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    double sq  = 0.0;
    for (size_t i = 0; i < n; ++i) {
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
    m.rmse             = std::sqrt(sq / static_cast<double>(n));
    return m;
}

Metrics compute_metrics(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        Metrics m;
        m.max_abs_diff = std::numeric_limits<double>::infinity();
        return m;
    }
    return compute_metrics(a.data(), b.data(), a.size());
}

std::vector<float> rand_vec(std::mt19937 & rng, size_t n, float scale = 0.08f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float>              v(n);
    for (float & x : v) {
        x = dist(rng);
    }
    return v;
}

bool parse_positive_int(const char * s, int & out) {
    if (s == nullptr || s[0] == '\0') {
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
    if (s == nullptr || s[0] == '\0') {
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
    ggml_backend_t      inner         = nullptr;
    int                 compute_calls = 0;
    int                 fail_on_call  = 0;
    ggml_guid           guid          = { 0x4d, 0x4f, 0x53, 0x53, 0x4c, 0x4f, 0x43, 0x41,
                                          0x4c, 0x54, 0x45, 0x53, 0x54, 0x30, 0x30, 0x32 };
    ggml_backend_reg    reg{};
    ggml_backend_device dev{};
    ggml_backend        backend{};

    static const char *       reg_get_name(ggml_backend_reg_t) { return "MOCK_LOCAL_ACCEL"; }
    static size_t             reg_get_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_get_dev(ggml_backend_reg_t r, size_t) {
        return &static_cast<MockAccelBackend *>(r->context)->dev;
    }

    static const char * dev_get_name(ggml_backend_dev_t) { return "MOCK_LOCAL_ACCEL0"; }
    static const char * dev_get_desc(ggml_backend_dev_t) { return "Mock accelerator over CPU"; }
    static void         dev_get_mem(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
        if (free_b) *free_b = 0;
        if (total_b) *total_b = 0;
    }
    static enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
    static void                       dev_get_props(ggml_backend_dev_t d, ggml_backend_dev_props * props) {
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

    static const char * be_get_name(ggml_backend_t) { return "MOCK_LOCAL_ACCEL"; }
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

        reg.api_version            = GGML_BACKEND_API_VERSION;
        reg.iface.get_name         = reg_get_name;
        reg.iface.get_device_count = reg_get_dev_count;
        reg.iface.get_device       = reg_get_dev;
        reg.context                = this;

        dev.iface.get_name        = dev_get_name;
        dev.iface.get_description = dev_get_desc;
        dev.iface.get_memory      = dev_get_mem;
        dev.iface.get_type        = dev_get_type;
        dev.iface.get_props       = dev_get_props;
        dev.iface.get_buffer_type = dev_get_buft;
        dev.iface.supports_op     = dev_supports_op;
        dev.iface.supports_buft   = dev_supports_buft;
        dev.reg                   = &reg;
        dev.context               = this;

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
        std::vector<float> out(n, 0.0f);
        if (descr == "<f4" || descr == "|f4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (descr == "<f8") {
            const auto * src = reinterpret_cast<const double *>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(src[i]);
            }
        }
        return out;
    }

    std::vector<int32_t> as_i32() const {
        const size_t         n = num_elements();
        std::vector<int32_t> out(n, 0);
        if (descr == "<i8") {
            const auto * src = reinterpret_cast<const int64_t *>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(src[i]);
            }
        } else if (descr == "<i4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(int32_t));
        }
        return out;
    }
};

uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t rd_u64(const uint8_t * p) {
    return static_cast<uint64_t>(rd_u32(p)) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32u);
}

bool parse_npy(const uint8_t * data, size_t size, NpyArray & out, std::string & err) {
    if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
        err = "invalid NPY magic";
        return false;
    }
    const uint8_t major = data[6];
    size_t        hlen  = 0;
    size_t        hoff  = 0;
    if (major == 1) {
        hlen = rd_u16(data + 8);
        hoff = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) {
            err = "truncated NPY v2/v3 header";
            return false;
        }
        hlen = rd_u32(data + 8);
        hoff = 12;
    } else {
        err = "unsupported NPY version";
        return false;
    }
    if (hoff + hlen > size) {
        err = "truncated NPY header payload";
        return false;
    }
    const std::string hdr(reinterpret_cast<const char *>(data + hoff), hlen);

    auto extract_quoted = [&](const std::string & key) -> std::string {
        const size_t k = hdr.find(key);
        if (k == std::string::npos) return "";
        const size_t q1 = hdr.find('\'', k + key.size());
        if (q1 == std::string::npos) return "";
        const size_t q2 = hdr.find('\'', q1 + 1);
        if (q2 == std::string::npos) return "";
        return hdr.substr(q1 + 1, q2 - q1 - 1);
    };

    out.descr = extract_quoted("'descr'");
    if (out.descr.empty()) {
        err = "missing descr in NPY header";
        return false;
    }
    const size_t sp = hdr.find("'shape'");
    if (sp == std::string::npos) {
        err = "missing shape in NPY header";
        return false;
    }
    const size_t lp = hdr.find('(', sp);
    const size_t rp = hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) {
        err = "malformed shape tuple in NPY header";
        return false;
    }
    out.shape.clear();
    std::stringstream ss(hdr.substr(lp + 1, rp - lp - 1));
    std::string       tok;
    while (std::getline(ss, tok, ',')) {
        const size_t f = tok.find_first_not_of(" \t\r\n");
        if (f == std::string::npos) continue;
        const size_t l = tok.find_last_not_of(" \t\r\n");
        char *       e = nullptr;
        long long    v = std::strtoll(tok.substr(f, l - f + 1).c_str(), &e, 10);
        out.shape.push_back(static_cast<int64_t>(v));
    }

    const size_t payload_off = hoff + hlen;
    out.raw.assign(data + payload_off, data + size);
    return true;
}

bool load_npz(const std::string & path, std::map<std::string, NpyArray> & out, std::string & err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open NPZ: " + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        err = "empty NPZ: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char *>(buf.data()), sz)) {
        err = "failed reading NPZ: " + path;
        return false;
    }

    out.clear();
    size_t pos = 0;
    while (pos + 30 <= buf.size()) {
        const uint32_t sig = rd_u32(buf.data() + pos);
        if (sig == 0x02014b50u || sig == 0x06054b50u) {
            break;
        }
        if (sig != 0x04034b50u) {
            err = "unexpected ZIP local file header signature";
            return false;
        }
        const uint16_t method    = rd_u16(buf.data() + pos + 8);
        uint64_t       comp_sz   = rd_u32(buf.data() + pos + 18);
        uint64_t       uncomp_sz = rd_u32(buf.data() + pos + 22);
        const uint16_t name_len  = rd_u16(buf.data() + pos + 26);
        const uint16_t extra_len = rd_u16(buf.data() + pos + 28);
        if (method != 0) {
            err = "compressed NPZ entry is not supported (use np.savez uncompressed)";
            return false;
        }
        if (pos + 30 + name_len + extra_len > buf.size()) {
            err = "truncated ZIP entry header";
            return false;
        }
        std::string name(reinterpret_cast<const char *>(buf.data() + pos + 30), name_len);
        const uint8_t * extra = buf.data() + pos + 30 + name_len;
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu) {
            size_t ep = 0;
            while (ep + 4 <= extra_len) {
                const uint16_t hid = rd_u16(extra + ep);
                const uint16_t hsz = rd_u16(extra + ep + 2);
                if (hid == 0x0001u && ep + 4 + hsz <= extra_len) {
                    size_t off = ep + 4;
                    if (uncomp_sz == 0xFFFFFFFFu && off + 8 <= ep + 4 + hsz) {
                        uncomp_sz = rd_u64(extra + off);
                        off += 8;
                    }
                    if (comp_sz == 0xFFFFFFFFu && off + 8 <= ep + 4 + hsz) {
                        comp_sz = rd_u64(extra + off);
                    }
                    break;
                }
                ep += 4 + hsz;
            }
        }
        const size_t data_pos = pos + 30 + name_len + extra_len;
        if (data_pos + comp_sz > buf.size()) {
            err = "truncated ZIP entry data";
            return false;
        }
        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name.resize(name.size() - 4);
        }
        NpyArray arr;
        if (!parse_npy(buf.data() + data_pos, static_cast<size_t>(comp_sz), arr, err)) {
            return false;
        }
        out[name] = std::move(arr);
        pos       = data_pos + static_cast<size_t>(comp_sz);
    }
    return !out.empty();
}

// =============================================================================
// Independent FP64 Mathematical Oracles (Qwen3 + RoPE-GPT2 Local Depth)
// =============================================================================

std::vector<double> fp64_linear(const std::vector<double> & x,
                                int64_t                     n_tokens,
                                int64_t                     in_d,
                                const std::vector<float> &  w, // [out_d, in_d] row-major
                                const std::vector<float> *  b, // [out_d] or nullptr
                                int64_t                     out_d) {
    std::vector<double> y(static_cast<size_t>(n_tokens * out_d), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t o = 0; o < out_d; ++o) {
            double acc = b != nullptr ? static_cast<double>((*b)[static_cast<size_t>(o)]) : 0.0;
            for (int64_t i = 0; i < in_d; ++i) {
                acc += x[static_cast<size_t>(t * in_d + i)] *
                       static_cast<double>(w[static_cast<size_t>(o * in_d + i)]);
            }
            y[static_cast<size_t>(t * out_d + o)] = acc;
        }
    }
    return y;
}

std::vector<double> fp64_rmsnorm(const std::vector<double> & x,
                                 int64_t                     n_rows,
                                 int64_t                     dim,
                                 const std::vector<float> &  w,
                                 double                      eps) {
    std::vector<double> y(x.size(), 0.0);
    for (int64_t r = 0; r < n_rows; ++r) {
        double mean_sq = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            const double v = x[static_cast<size_t>(r * dim + i)];
            mean_sq += v * v;
        }
        mean_sq /= static_cast<double>(dim);
        const double inv = 1.0 / std::sqrt(mean_sq + eps);
        for (int64_t i = 0; i < dim; ++i) {
            y[static_cast<size_t>(r * dim + i)] =
                x[static_cast<size_t>(r * dim + i)] * inv * static_cast<double>(w[static_cast<size_t>(i)]);
        }
    }
    return y;
}

std::vector<double> fp64_layernorm(const std::vector<double> & x,
                                   int64_t                     n_rows,
                                   int64_t                     dim,
                                   const std::vector<float> &  w,
                                   const std::vector<float> *  b,
                                   double                      eps) {
    std::vector<double> y(x.size(), 0.0);
    for (int64_t r = 0; r < n_rows; ++r) {
        double mean = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            mean += x[static_cast<size_t>(r * dim + i)];
        }
        mean /= static_cast<double>(dim);
        double var = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            const double d = x[static_cast<size_t>(r * dim + i)] - mean;
            var += d * d;
        }
        var /= static_cast<double>(dim);
        const double inv = 1.0 / std::sqrt(var + eps);
        for (int64_t i = 0; i < dim; ++i) {
            double v = (x[static_cast<size_t>(r * dim + i)] - mean) * inv *
                       static_cast<double>(w[static_cast<size_t>(i)]);
            if (b != nullptr) {
                v += static_cast<double>((*b)[static_cast<size_t>(i)]);
            }
            y[static_cast<size_t>(r * dim + i)] = v;
        }
    }
    return y;
}

void fp64_rope_neox(std::vector<double> & x, int64_t T, int64_t H, int64_t D, double base) {
    const int64_t half = D / 2;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < half; ++i) {
            const double theta = static_cast<double>(t) / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(D));
            const double c     = std::cos(theta);
            const double s     = std::sin(theta);
            for (int64_t h = 0; h < H; ++h) {
                const size_t i0 = static_cast<size_t>((t * H + h) * D + i);
                const size_t i1 = static_cast<size_t>((t * H + h) * D + half + i);
                const double v0 = x[i0];
                const double v1 = x[i1];
                x[i0]           = v0 * c - v1 * s;
                x[i1]           = v1 * c + v0 * s;
            }
        }
    }
}

void fp64_rope_normal(std::vector<double> & x, int64_t T, int64_t H, int64_t D, double base) {
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < D; i += 2) {
            const double theta = static_cast<double>(t) / std::pow(base, static_cast<double>(i) / static_cast<double>(D));
            const double c     = std::cos(theta);
            const double s     = std::sin(theta);
            for (int64_t h = 0; h < H; ++h) {
                const size_t i0 = static_cast<size_t>((t * H + h) * D + i);
                const size_t i1 = static_cast<size_t>((t * H + h) * D + i + 1);
                const double v0 = x[i0];
                const double v1 = x[i1];
                x[i0]           = v0 * c - v1 * s;
                x[i1]           = v1 * c + v0 * s;
            }
        }
    }
}

double fp64_silu(double v) {
    return v / (1.0 + std::exp(-v));
}

double fp64_gelu_tanh(double v) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    return 0.5 * v * (1.0 + std::tanh(kSqrt2OverPi * (v + 0.044715 * v * v * v)));
}

// =============================================================================
// Synthetic MOSS-TTS GGUF Model Spec & Builder
// =============================================================================

struct SynQwen3Layer {
    std::vector<float> attn_norm, ffn_norm;
    std::vector<float> wq, wk, wv, wo;
    std::vector<float> q_norm, k_norm;
    std::vector<float> wgate, wup, wdown;
};

struct SynLocalLayer {
    std::vector<float> ln1_w, ln1_b;
    std::vector<float> c_attn_w, c_attn_b;
    std::vector<float> c_proj_w, c_proj_b;
    std::vector<float> ln2_w, ln2_b;
    std::vector<float> fc_in_w, fc_in_b;
    std::vector<float> fc_out_w, fc_out_b;
};

struct SynMossTtsModel {
    // Global Qwen3
    uint32_t g_layers   = 2;
    uint32_t d          = 160; // Divisible by 32 and gives head_dim=80 with local_heads=2!
    uint32_t g_ffn      = 320;
    uint32_t g_heads    = 4;
    uint32_t g_kv_heads = 2;
    uint32_t g_head_dim = 40;
    uint32_t g_ctx      = 128;
    uint32_t vocab_size = 160;
    float    g_norm_eps = 1e-6f;
    float    g_rope     = 1000000.0f;

    // Local Depth RoPE-GPT2
    uint32_t    l_layers   = 1;
    uint32_t    l_heads    = 2;
    uint32_t    l_head_dim = 80; // Exact v1.5 head_dim=80!
    uint32_t    l_ffn      = 320;
    uint32_t    l_max_seq  = 13;
    float       l_norm_eps  = 1e-6f;
    float       l_rope      = 1000000.0f;
    std::string l_rope_type = "normal";
    std::string l_act       = "silu";

    // RVQ & special tokens
    uint32_t          n_vq       = 12;
    uint32_t          audio_vocab = 32;
    uint32_t          audio_pad  = 32;
    int32_t           pad_id     = 140;
    int32_t           im_start   = 141;
    int32_t           im_end     = 142;
    int32_t           user_slot  = 143;
    int32_t           asst_slot  = 144;
    int32_t           aud_start  = 145;
    int32_t           aud_end    = 146;
    std::vector<bool> tied_audio;

    // Weights
    std::vector<float>         tok_embd;
    std::vector<float>         output_w;
    std::vector<float>         output_norm;
    std::vector<SynQwen3Layer> qwen_layers;

    std::vector<SynLocalLayer>      local_layers;
    std::vector<float>              local_pos_embd;    // optional [l_max_seq, d] when l_rope_type == "none"
    std::vector<float>              local_lnf_w, local_lnf_b;
    std::vector<float>              local_text_head_w; // [2, d] independent from tok_embd!
    std::vector<float>              local_text_head_b; // optional [2]
    std::vector<std::vector<float>> audio_embd;        // [n_vq][audio_vocab * d]
    std::vector<std::vector<float>> audio_head_untied; // optional [n_vq]
};

SynMossTtsModel build_syn_moss_model(uint32_t seed,
                                     uint32_t d          = 160,
                                     uint32_t g_heads    = 4,
                                     uint32_t g_kv_heads = 2,
                                     uint32_t l_layers   = 1,
                                     uint32_t l_heads    = 2,
                                     uint32_t n_vq       = 12,
                                     std::string l_act   = "silu") {
    std::mt19937    rng(seed);
    SynMossTtsModel m;
    m.d          = d;
    m.g_ffn      = d * 2;
    m.g_heads    = g_heads;
    m.g_kv_heads = g_kv_heads;
    m.g_head_dim = d / g_heads;
    m.l_layers   = l_layers;
    m.l_heads    = l_heads;
    m.l_head_dim = d / l_heads;
    m.l_ffn      = d * 2;
    m.n_vq       = n_vq;
    m.l_max_seq  = n_vq + 1u;
    m.l_act      = std::move(l_act);
    m.tied_audio.assign(n_vq, true);

    m.tok_embd    = rand_vec(rng, static_cast<size_t>(m.vocab_size) * m.d, 0.1f);
    m.output_w    = rand_vec(rng, static_cast<size_t>(m.vocab_size) * m.d, 0.08f);
    m.output_norm.assign(m.d, 1.0f);
    for (float & v : m.output_norm) {
        v += rand_vec(rng, 1, 0.05f)[0];
    }

    m.qwen_layers.resize(m.g_layers);
    for (auto & ly : m.qwen_layers) {
        ly.attn_norm.assign(m.d, 1.0f);
        ly.ffn_norm.assign(m.d, 1.0f);
        ly.q_norm.assign(m.g_head_dim, 1.0f);
        ly.k_norm.assign(m.g_head_dim, 1.0f);
        ly.wq    = rand_vec(rng, static_cast<size_t>(m.g_heads * m.g_head_dim) * m.d, 0.06f);
        ly.wk    = rand_vec(rng, static_cast<size_t>(m.g_kv_heads * m.g_head_dim) * m.d, 0.06f);
        ly.wv    = rand_vec(rng, static_cast<size_t>(m.g_kv_heads * m.g_head_dim) * m.d, 0.06f);
        ly.wo    = rand_vec(rng, static_cast<size_t>(m.d) * (m.g_heads * m.g_head_dim), 0.06f);
        ly.wgate = rand_vec(rng, static_cast<size_t>(m.g_ffn) * m.d, 0.06f);
        ly.wup   = rand_vec(rng, static_cast<size_t>(m.g_ffn) * m.d, 0.06f);
        ly.wdown = rand_vec(rng, static_cast<size_t>(m.d) * m.g_ffn, 0.06f);
    }

    m.local_layers.resize(m.l_layers);
    for (auto & ly : m.local_layers) {
        ly.ln1_w.assign(m.d, 1.0f);
        ly.ln1_b    = rand_vec(rng, m.d, 0.02f);
        ly.ln2_w.assign(m.d, 1.0f);
        ly.ln2_b    = rand_vec(rng, m.d, 0.02f);
        ly.c_attn_w = rand_vec(rng, static_cast<size_t>(3 * m.d) * m.d, 0.06f);
        ly.c_attn_b = rand_vec(rng, 3 * m.d, 0.02f);
        ly.c_proj_w = rand_vec(rng, static_cast<size_t>(m.d) * m.d, 0.06f);
        ly.c_proj_b = rand_vec(rng, m.d, 0.02f);
        ly.fc_in_w  = rand_vec(rng, static_cast<size_t>(m.l_ffn) * m.d, 0.06f);
        ly.fc_in_b  = rand_vec(rng, m.l_ffn, 0.02f);
        ly.fc_out_w = rand_vec(rng, static_cast<size_t>(m.d) * m.l_ffn, 0.06f);
        ly.fc_out_b = rand_vec(rng, m.d, 0.02f);
    }
    m.local_lnf_w.assign(m.d, 1.0f);
    m.local_lnf_b       = rand_vec(rng, m.d, 0.02f);
    m.local_text_head_w = rand_vec(rng, static_cast<size_t>(2) * m.d, 0.2f);
    // Bias row 0 (continue) slightly higher on average for synthetic synthesis tests unless overridden
    m.audio_embd.resize(m.n_vq);
    m.audio_head_untied.resize(m.n_vq);
    for (uint32_t k = 0; k < m.n_vq; ++k) {
        m.audio_embd[k] = rand_vec(rng, static_cast<size_t>(m.audio_vocab) * m.d, 0.1f);
    }
    return m;
}

struct SynWriteOpts {
    bool      include_qwen3          = true;
    bool      include_output_weight  = false;
    bool      set_skip_lm_head       = true;
    bool      include_moss_local     = true;
    ggml_type matrix_type            = GGML_TYPE_F32;
    bool      bad_schema             = false;
    bool      missing_local_head     = false;
    bool      nan_in_local_weight    = false;
    bool      inf_in_audio_embd      = false;
    bool      f16_nan_in_local_w     = false;
    bool      bf16_inf_in_local_w    = false;
    bool      bad_head_dim_meta      = false;
    bool      i32_position_embd      = false;
};

bool write_syn_moss_gguf(const SynMossTtsModel & m, const std::string & path, const SynWriteOpts & opts = {}) {
    gguf_context * g = gguf_init_empty();
    if (!g) return false;

    gguf_set_val_str(g, "general.architecture", "qwen3");
    gguf_set_val_str(g, "general.name", "synthetic-moss-tts");

    gguf_set_val_u32(g, "qwen3.context_length", m.g_ctx);
    gguf_set_val_u32(g, "qwen3.embedding_length", m.d);
    gguf_set_val_u32(g, "qwen3.block_count", m.g_layers);
    gguf_set_val_u32(g, "qwen3.feed_forward_length", m.g_ffn);
    gguf_set_val_u32(g, "qwen3.attention.head_count", m.g_heads);
    gguf_set_val_u32(g, "qwen3.attention.head_count_kv", m.g_kv_heads);
    gguf_set_val_u32(g, "qwen3.attention.key_length", m.g_head_dim);
    gguf_set_val_u32(g, "qwen3.attention.value_length", m.g_head_dim);
    gguf_set_val_f32(g, "qwen3.attention.layer_norm_rms_epsilon", m.g_norm_eps);
    gguf_set_val_u32(g, "qwen3.rope.dimension_count", m.g_head_dim);
    gguf_set_val_f32(g, "qwen3.rope.freq_base", m.g_rope);

    // Simple ASCII + special-token llama tokenizer so llama_tokenize works offline.
    std::vector<std::string> tok_strs(m.vocab_size);
    std::vector<float>       tok_scores(m.vocab_size, -1.0f);
    std::vector<int32_t>     tok_types(m.vocab_size, 1); // NORMAL
    for (uint32_t i = 0; i < m.vocab_size; ++i) {
        tok_strs[i] = "<tok" + std::to_string(i) + ">";
    }
    tok_strs[0]  = "<unk>";
    tok_types[0] = 2; // UNKNOWN
    // Map printable ASCII 32..126 to token IDs 1..95, plus newline/tab at 96..97
    for (int ch = 32; ch <= 126; ++ch) {
        const uint32_t id = static_cast<uint32_t>(ch - 31);
        tok_strs[id]      = std::string(1, static_cast<char>(ch));
        tok_scores[id]    = 0.0f;
    }
    tok_strs[96]   = "\n";
    tok_scores[96] = 0.0f;
    tok_strs[97]   = "\t";
    tok_scores[97] = 0.0f;
    tok_strs[98]   = "\xE2\x96\x81"; // SentencePiece space marker
    tok_scores[98] = 0.0f;

    auto set_ctrl = [&](int32_t id, const char * text) {
        tok_strs[static_cast<size_t>(id)]   = text;
        tok_types[static_cast<size_t>(id)]  = 3; // CONTROL
        tok_scores[static_cast<size_t>(id)] = 0.0f;
    };
    set_ctrl(m.pad_id, "<|endoftext|>");
    set_ctrl(m.im_start, "<|im_start|>");
    set_ctrl(m.im_end, "<|im_end|>");
    set_ctrl(m.user_slot, "<|vision_pad|>");
    set_ctrl(m.asst_slot, "<|video_pad|>");
    set_ctrl(m.aud_start, "<|audio_start|>");
    set_ctrl(m.aud_end, "<|audio_end|>");

    std::vector<const char *> tok_ptrs(m.vocab_size);
    for (uint32_t i = 0; i < m.vocab_size; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0u);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(m.im_end));
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", static_cast<uint32_t>(m.pad_id));
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);

    if (opts.set_skip_lm_head) {
        gguf_set_val_bool(g, "moss_tts.global.skip_lm_head", true);
    }

    if (opts.include_moss_local) {
        gguf_set_val_u32(g, "moss_tts.schema_version", opts.bad_schema ? 99u : 1u);
        gguf_set_val_str(g, "moss_tts.architecture", "moss_tts_local");
        gguf_set_val_str(g, "moss_tts.variant", "v1.5");
        gguf_set_val_str(g, "moss_tts.local.backbone_type", "gpt2");
        gguf_set_val_u32(g, "moss_tts.local.block_count", m.l_layers);
        gguf_set_val_u32(g, "moss_tts.local.embedding_length", m.d);
        gguf_set_val_u32(g, "moss_tts.local.feed_forward_length", m.l_ffn);
        gguf_set_val_u32(g, "moss_tts.local.head_count", m.l_heads);
        gguf_set_val_u32(g, "moss_tts.local.head_dim", opts.bad_head_dim_meta ? (m.l_head_dim + 1u) : m.l_head_dim);
        gguf_set_val_u32(g, "moss_tts.local.max_seq_len", m.l_max_seq);
        gguf_set_val_str(g, "moss_tts.local.norm_type", "layer_norm");
        gguf_set_val_f32(g, "moss_tts.local.norm_eps", m.l_norm_eps);
        gguf_set_val_str(g, "moss_tts.local.rope_type", m.l_rope_type.c_str());
        gguf_set_val_f32(g, "moss_tts.local.rope_freq_base", m.l_rope);
        gguf_set_val_str(g, "moss_tts.local.activation", m.l_act.c_str());

        gguf_set_val_u32(g, "moss_tts.rvq.num_codebooks", m.n_vq);
        gguf_set_val_u32(g, "moss_tts.rvq.audio_vocab_size", m.audio_vocab);
        std::vector<uint32_t> cb_sizes(m.n_vq, m.audio_vocab);
        gguf_set_arr_data(g, "moss_tts.rvq.codebook_sizes", GGUF_TYPE_UINT32, cb_sizes.data(), cb_sizes.size());
        gguf_set_val_u32(g, "moss_tts.rvq.audio_pad_token_id", m.audio_pad);
        gguf_set_val_u32(g, "moss_tts.sampling_rate", 48000u);
        gguf_set_val_f32(g, "moss_tts.frame_rate_hz", 12.5f);

        gguf_set_val_u32(g, "moss_tts.special_tokens.pad_token_id", static_cast<uint32_t>(m.pad_id));
        gguf_set_val_u32(g, "moss_tts.special_tokens.im_start_token_id", static_cast<uint32_t>(m.im_start));
        gguf_set_val_u32(g, "moss_tts.special_tokens.im_end_token_id", static_cast<uint32_t>(m.im_end));
        gguf_set_val_u32(g, "moss_tts.special_tokens.audio_start_token_id", static_cast<uint32_t>(m.aud_start));
        gguf_set_val_u32(g, "moss_tts.special_tokens.audio_end_token_id", static_cast<uint32_t>(m.aud_end));
        gguf_set_val_u32(g, "moss_tts.special_tokens.audio_user_slot_token_id", static_cast<uint32_t>(m.user_slot));
        gguf_set_val_u32(g, "moss_tts.special_tokens.audio_assistant_slot_token_id", static_cast<uint32_t>(m.asst_slot));

        gguf_set_val_str(g, "moss_tts.local_text_head.mode", "binary");
        std::vector<uint32_t> cands = { static_cast<uint32_t>(m.asst_slot), static_cast<uint32_t>(m.aud_end) };
        gguf_set_arr_data(g, "moss_tts.local_text_head.candidate_token_ids", GGUF_TYPE_UINT32, cands.data(), cands.size());
        gguf_set_val_bool(g, "moss_tts.local_text_head.present", true);
        gguf_set_val_bool(g, "moss_tts.local_text_head.independent", true);

        std::vector<int8_t> tied_i8(m.n_vq, 1);
        for (uint32_t k = 0; k < m.n_vq; ++k) {
            tied_i8[k] = m.tied_audio[k] ? 1 : 0;
        }
        gguf_set_arr_data(g, "moss_tts.tied.audio_lm_heads", GGUF_TYPE_BOOL, tied_i8.data(), tied_i8.size());
        gguf_set_val_bool(g, "moss_tts.quant_guard.local_kv_must_be_f16", (m.l_head_dim % 32u) != 0u);
    }

    ggml_init_params gp{};
    gp.mem_size   = 128u * 1024u * 1024u;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = false;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        gguf_free(g);
        return false;
    }

    auto add_1d = [&](const std::string & name, const std::vector<float> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(data.size()));
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        gguf_add_tensor(g, t);
    };

    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, const std::vector<float> & data,
                      ggml_type dtype) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, dtype, ne0, ne1);
        ggml_set_name(t, name.c_str());
        const size_t n = static_cast<size_t>(ne0 * ne1);
        if (dtype == GGML_TYPE_F32) {
            std::memcpy(t->data, data.data(), n * sizeof(float));
        } else if (dtype == GGML_TYPE_F16) {
            auto * dst = static_cast<ggml_fp16_t *>(t->data);
            for (size_t i = 0; i < n; ++i) {
                dst[i] = ggml_fp32_to_fp16(data[i]);
            }
        } else if (dtype == GGML_TYPE_BF16) {
            auto * dst = static_cast<ggml_bf16_t *>(t->data);
            for (size_t i = 0; i < n; ++i) {
                dst[i] = ggml_fp32_to_bf16(data[i]);
            }
        }
        gguf_add_tensor(g, t);
        return t;
    };

    if (opts.include_qwen3) {
        add_2d("token_embd.weight", m.d, m.vocab_size, m.tok_embd, opts.matrix_type);
        add_1d("output_norm.weight", m.output_norm);
        if (opts.include_output_weight) {
            add_2d("output.weight", m.d, m.vocab_size, m.output_w, opts.matrix_type);
        }
        for (uint32_t i = 0; i < m.g_layers; ++i) {
            const auto &      ly = m.qwen_layers[i];
            const std::string p  = "blk." + std::to_string(i) + ".";
            add_1d(p + "attn_norm.weight", ly.attn_norm);
            add_2d(p + "attn_q.weight", m.d, m.g_heads * m.g_head_dim, ly.wq, opts.matrix_type);
            add_2d(p + "attn_k.weight", m.d, m.g_kv_heads * m.g_head_dim, ly.wk, opts.matrix_type);
            add_2d(p + "attn_v.weight", m.d, m.g_kv_heads * m.g_head_dim, ly.wv, opts.matrix_type);
            add_2d(p + "attn_output.weight", m.g_heads * m.g_head_dim, m.d, ly.wo, opts.matrix_type);
            add_1d(p + "attn_q_norm.weight", ly.q_norm);
            add_1d(p + "attn_k_norm.weight", ly.k_norm);
            add_1d(p + "ffn_norm.weight", ly.ffn_norm);
            add_2d(p + "ffn_gate.weight", m.d, m.g_ffn, ly.wgate, opts.matrix_type);
            add_2d(p + "ffn_up.weight", m.d, m.g_ffn, ly.wup, opts.matrix_type);
            add_2d(p + "ffn_down.weight", m.g_ffn, m.d, ly.wdown, opts.matrix_type);
        }
    }

    if (opts.include_moss_local) {
        for (uint32_t i = 0; i < m.l_layers; ++i) {
            const auto &      ly = m.local_layers[i];
            const std::string p  = "moss_tts.local.blk." + std::to_string(i) + ".";
            add_1d(p + "attn_norm.weight", ly.ln1_w);
            add_1d(p + "attn_norm.bias", ly.ln1_b);
            std::vector<float> qkv_w = ly.c_attn_w;
            if (i == 0 && opts.nan_in_local_weight) {
                qkv_w[3] = std::numeric_limits<float>::quiet_NaN();
            }
            ggml_type qkv_dt = opts.matrix_type;
            if (i == 0 && opts.f16_nan_in_local_w) {
                qkv_dt = GGML_TYPE_F16;
            } else if (i == 0 && opts.bf16_inf_in_local_w) {
                qkv_dt = GGML_TYPE_BF16;
            }
            ggml_tensor * t_qkv = add_2d(p + "attn_qkv.weight", m.d, 3 * m.d, qkv_w, qkv_dt);
            if (i == 0 && opts.f16_nan_in_local_w) {
                const uint16_t qnan = 0x7E00u;
                std::memcpy(static_cast<uint8_t *>(t_qkv->data) + 4, &qnan, 2);
            }
            if (i == 0 && opts.bf16_inf_in_local_w) {
                const uint16_t pinf = 0x7F80u;
                std::memcpy(static_cast<uint8_t *>(t_qkv->data) + 4, &pinf, 2);
            }
            add_1d(p + "attn_qkv.bias", ly.c_attn_b);
            add_2d(p + "attn_output.weight", m.d, m.d, ly.c_proj_w, opts.matrix_type);
            add_1d(p + "attn_output.bias", ly.c_proj_b);
            add_1d(p + "ffn_norm.weight", ly.ln2_w);
            add_1d(p + "ffn_norm.bias", ly.ln2_b);
            add_2d(p + "ffn_up.weight", m.d, m.l_ffn, ly.fc_in_w, opts.matrix_type);
            add_1d(p + "ffn_up.bias", ly.fc_in_b);
            add_2d(p + "ffn_down.weight", m.l_ffn, m.d, ly.fc_out_w, opts.matrix_type);
            add_1d(p + "ffn_down.bias", ly.fc_out_b);
        }
        add_1d("moss_tts.local.output_norm.weight", m.local_lnf_w);
        add_1d("moss_tts.local.output_norm.bias", m.local_lnf_b);
        if (m.l_rope_type == "none") {
            if (opts.i32_position_embd) {
                ggml_tensor * t_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, m.d, m.l_max_seq);
                ggml_set_name(t_pos, "moss_tts.local.position_embd.weight");
                std::memset(t_pos->data, 0, ggml_nbytes(t_pos));
                gguf_add_tensor(g, t_pos);
            } else if (!m.local_pos_embd.empty()) {
                add_2d("moss_tts.local.position_embd.weight", m.d, m.l_max_seq, m.local_pos_embd, opts.matrix_type);
            }
        }
        if (!opts.missing_local_head) {
            add_2d("moss_tts.local_text_lm_head.weight", m.d, 2, m.local_text_head_w, GGML_TYPE_F32);
            if (!m.local_text_head_b.empty()) {
                add_1d("moss_tts.local_text_lm_head.bias", m.local_text_head_b);
            }
        }
        for (uint32_t k = 0; k < m.n_vq; ++k) {
            std::vector<float> ew = m.audio_embd[k];
            if (k == 0 && opts.inf_in_audio_embd) {
                ew[5] = std::numeric_limits<float>::infinity();
            }
            add_2d("moss_tts.audio_embd." + std::to_string(k) + ".weight", m.d, m.audio_vocab, ew, opts.matrix_type);
            if (!m.tied_audio[k] && !m.audio_head_untied[k].empty()) {
                add_2d("moss_tts.audio_lm_head." + std::to_string(k) + ".weight", m.d, m.audio_vocab,
                       m.audio_head_untied[k], opts.matrix_type);
            }
        }
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// Minimal synthetic 48 kHz MossAudioCodec GGUF (supports configurable num_channels and split_role)
bool write_syn_codec_gguf(uint32_t            seed,
                          uint32_t            n_vq,
                          uint32_t            cb_size,
                          const std::string & path,
                          uint32_t            num_channels = 2u,
                          const std::string & split_role   = "unified") {
    std::mt19937 rng(seed);
    gguf_context * g = gguf_init_empty();
    if (!g) return false;

    const bool     has_enc    = (split_role == "unified" || split_role == "encoder");
    const bool     has_dec    = (split_role == "unified" || split_role == "decoder");
    const uint32_t sr         = 48000u;
    const uint32_t ds         = 16u;  // 16 samples/ch per frame
    const uint32_t ch         = num_channels;
    const uint32_t patch0     = ds * ch;
    const uint32_t code_dim   = 16u;
    const uint32_t rvq_dim    = 16u;
    const uint32_t cb_dim     = 8u;
    const uint32_t d_model    = 16u;
    const uint32_t n_heads    = 2u;
    const uint32_t ffn_dim    = 32u;
    const uint32_t ctx_tokens = 16u;

    const char * arch = (split_role == "encoder") ? "moss_audio_encoder"
                                                  : ((split_role == "decoder") ? "moss_audio_decoder" : "moss_audio_codec");
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, "moss_audio.schema_version", 1u);
    gguf_set_val_str(g, "moss_audio.variant", "v2");
    gguf_set_val_str(g, "moss_audio.split_role", split_role.c_str());
    gguf_set_val_u32(g, "moss_audio.sample_rate", sr);
    gguf_set_val_u32(g, "moss_audio.downsample_rate", ds);
    gguf_set_val_u32(g, "moss_audio.num_channels", ch);
    gguf_set_val_bool(g, "moss_audio.enable_channel_interleave", ch > 1u);
    gguf_set_val_u32(g, "moss_audio.channel_interleave_factor", ch);
    gguf_set_val_u32(g, "moss_audio.internal_sample_rate", sr * ch);
    gguf_set_val_f32(g, "moss_audio.frame_rate_hz", 12.5f);
    gguf_set_val_str(g, "moss_audio.channel_layout", ch == 1u ? "mono" : "interleaved_stereo");
    gguf_set_val_u32(g, "moss_audio.code_dim", code_dim);
    gguf_set_val_str(g, "moss_audio.activation", "gelu_erf");
    gguf_set_val_f32(g, "moss_audio.norm_eps", 1e-5f);
    gguf_set_val_str(g, "moss_audio.rope_type", "normal");

    // Quantizer metadata
    gguf_set_val_str(g, "moss_audio.quantizer.type", "rlfq");
    gguf_set_val_u32(g, "moss_audio.quantizer.input_dim", code_dim);
    gguf_set_val_u32(g, "moss_audio.quantizer.rvq_dim", rvq_dim);
    gguf_set_val_u32(g, "moss_audio.quantizer.output_dim", code_dim);
    gguf_set_val_u32(g, "moss_audio.quantizer.num_quantizers", n_vq);
    gguf_set_val_u32(g, "moss_audio.quantizer.codebook_size", cb_size);
    gguf_set_val_u32(g, "moss_audio.quantizer.codebook_dim", cb_dim);
    gguf_set_val_f32(g, "moss_audio.quantizer.l2_norm_eps", 1e-12f);

    // Encoder: [PatchedPretransform(patch0), ProjectedTransformer(patch0 -> code_dim)]
    if (has_enc) {
        gguf_set_val_u32(g, "moss_audio.encoder.stage_count", 2u);
        const char * enc_types[2] = { "PatchedPretransform", "Transformer" };
        gguf_set_arr_str(g, "moss_audio.encoder.module_types", enc_types, 2);
        uint32_t enc_patch_idx[1]   = { 0u };
        uint32_t enc_patch_sz[1]    = { patch0 };
        uint32_t enc_blk_idx[1]     = { 1u };
        uint32_t enc_in_dim[1]      = { patch0 };
        uint32_t enc_out_dim[1]     = { code_dim };
        uint32_t enc_d_model[1]     = { d_model };
        uint32_t enc_heads[1]       = { n_heads };
        uint32_t enc_layers[1]      = { 1u };
        uint32_t enc_ffn[1]         = { ffn_dim };
        uint32_t enc_ctx[1]         = { ctx_tokens };
        float    enc_ls[1]          = { 0.01f };
        float    enc_mp[1]          = { 10000.0f };
        int8_t   enc_causal[1]      = { 1 };
        const char * enc_norm[1]    = { "layer_norm" };
        const char * enc_gating[1]  = { "none" };

        gguf_set_arr_data(g, "moss_audio.encoder.patch_module_indices", GGUF_TYPE_UINT32, enc_patch_idx, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.patch_sizes", GGUF_TYPE_UINT32, enc_patch_sz, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_module_indices", GGUF_TYPE_UINT32, enc_blk_idx, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_input_dims", GGUF_TYPE_UINT32, enc_in_dim, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_output_dims", GGUF_TYPE_UINT32, enc_out_dim, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_d_models", GGUF_TYPE_UINT32, enc_d_model, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_num_heads", GGUF_TYPE_UINT32, enc_heads, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_num_layers", GGUF_TYPE_UINT32, enc_layers, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_ffn_dims", GGUF_TYPE_UINT32, enc_ffn, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_contexts", GGUF_TYPE_UINT32, enc_ctx, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_layer_scales", GGUF_TYPE_FLOAT32, enc_ls, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_max_periods", GGUF_TYPE_FLOAT32, enc_mp, 1);
        gguf_set_arr_data(g, "moss_audio.encoder.block_causal", GGUF_TYPE_BOOL, enc_causal, 1);
        gguf_set_arr_str(g, "moss_audio.encoder.block_norms", enc_norm, 1);
        gguf_set_arr_str(g, "moss_audio.encoder.block_gating", enc_gating, 1);
    }

    // Decoder: [ProjectedTransformer(code_dim -> patch0), PatchedPretransform(patch0)]
    if (has_dec) {
        gguf_set_val_u32(g, "moss_audio.decoder.stage_count", 2u);
        const char * dec_types[2] = { "Transformer", "PatchedPretransform" };
        gguf_set_arr_str(g, "moss_audio.decoder.module_types", dec_types, 2);
        uint32_t dec_patch_idx[1]   = { 1u };
        uint32_t dec_patch_sz[1]    = { patch0 };
        uint32_t dec_blk_idx[1]     = { 0u };
        uint32_t dec_in_dim[1]      = { code_dim };
        uint32_t dec_out_dim[1]     = { patch0 };
        uint32_t dec_d_model[1]     = { d_model };
        uint32_t dec_heads[1]       = { n_heads };
        uint32_t dec_layers[1]      = { 1u };
        uint32_t dec_ffn[1]         = { ffn_dim };
        uint32_t dec_ctx[1]         = { ctx_tokens };
        float    dec_ls[1]          = { 0.01f };
        float    dec_mp[1]          = { 10000.0f };
        int8_t   dec_causal[1]      = { 1 };
        const char * dec_norm[1]    = { "layer_norm" };
        const char * dec_gating[1]  = { "none" };

        gguf_set_arr_data(g, "moss_audio.decoder.patch_module_indices", GGUF_TYPE_UINT32, dec_patch_idx, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.patch_sizes", GGUF_TYPE_UINT32, dec_patch_sz, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_module_indices", GGUF_TYPE_UINT32, dec_blk_idx, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_input_dims", GGUF_TYPE_UINT32, dec_in_dim, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_output_dims", GGUF_TYPE_UINT32, dec_out_dim, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_d_models", GGUF_TYPE_UINT32, dec_d_model, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_num_heads", GGUF_TYPE_UINT32, dec_heads, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_num_layers", GGUF_TYPE_UINT32, dec_layers, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_ffn_dims", GGUF_TYPE_UINT32, dec_ffn, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_contexts", GGUF_TYPE_UINT32, dec_ctx, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_layer_scales", GGUF_TYPE_FLOAT32, dec_ls, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_max_periods", GGUF_TYPE_FLOAT32, dec_mp, 1);
        gguf_set_arr_data(g, "moss_audio.decoder.block_causal", GGUF_TYPE_BOOL, dec_causal, 1);
        gguf_set_arr_str(g, "moss_audio.decoder.block_norms", dec_norm, 1);
        gguf_set_arr_str(g, "moss_audio.decoder.block_gating", dec_gating, 1);
    }

    ggml_init_params gp{};
    gp.mem_size   = 16u * 1024u * 1024u;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = false;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        gguf_free(g);
        return false;
    }

    auto add_1d = [&](const std::string & name, const std::vector<float> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(data.size()));
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        gguf_add_tensor(g, t);
    };
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, const std::vector<float> & data) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, data.data(), static_cast<size_t>(ne0 * ne1) * sizeof(float));
        gguf_add_tensor(g, t);
    };

    auto add_block = [&](const std::string & pfx, uint32_t in_d, uint32_t out_d) {
        add_2d(pfx + "in_proj.weight", in_d, d_model, rand_vec(rng, in_d * d_model, 0.2f));
        add_2d(pfx + "out_proj.weight", d_model, out_d, rand_vec(rng, d_model * out_d, 0.2f));
        const std::string lp = pfx + "blk.0.";
        add_1d(lp + "attn_norm.weight", std::vector<float>(d_model, 1.0f));
        add_1d(lp + "attn_norm.bias", std::vector<float>(d_model, 0.0f));
        add_2d(lp + "attn_qkv.weight", d_model, 3 * d_model, rand_vec(rng, 3 * d_model * d_model, 0.1f));
        add_2d(lp + "attn_output.weight", d_model, d_model, rand_vec(rng, d_model * d_model, 0.1f));
        add_1d(lp + "attn_scale", std::vector<float>(d_model, 0.01f));
        add_1d(lp + "ffn_norm.weight", std::vector<float>(d_model, 1.0f));
        add_1d(lp + "ffn_norm.bias", std::vector<float>(d_model, 0.0f));
        add_2d(lp + "ffn_up.weight", d_model, ffn_dim, rand_vec(rng, d_model * ffn_dim, 0.1f));
        add_2d(lp + "ffn_down.weight", ffn_dim, d_model, rand_vec(rng, ffn_dim * d_model, 0.1f));
        add_1d(lp + "ffn_scale", std::vector<float>(d_model, 0.01f));
    };

    if (has_enc) {
        add_block("enc.1.", patch0, code_dim);
    }
    if (has_dec) {
        add_block("dec.0.", code_dim, patch0);
    }

    if (has_enc) {
        add_2d("quantizer.in_proj.weight", code_dim, rvq_dim, rand_vec(rng, code_dim * rvq_dim, 0.15f));
        add_1d("quantizer.in_proj.bias", std::vector<float>(rvq_dim, 0.0f));
    }
    if (has_dec) {
        add_2d("quantizer.out_proj.weight", rvq_dim, code_dim, rand_vec(rng, rvq_dim * code_dim, 0.15f));
        add_1d("quantizer.out_proj.bias", std::vector<float>(code_dim, 0.0f));
    }
    for (uint32_t q = 0; q < n_vq; ++q) {
        const std::string qp = "quantizer.vq." + std::to_string(q) + ".";
        add_2d(qp + "codebook.weight", cb_dim, cb_size, rand_vec(rng, cb_dim * cb_size, 0.5f));
        if (has_enc) {
            add_2d(qp + "in_proj.weight", rvq_dim, cb_dim, rand_vec(rng, rvq_dim * cb_dim, 0.15f));
            add_1d(qp + "in_proj.bias", std::vector<float>(cb_dim, 0.0f));
        }
        add_2d(qp + "out_proj.weight", cb_dim, rvq_dim, rand_vec(rng, cb_dim * rvq_dim, 0.15f));
        add_1d(qp + "out_proj.bias", std::vector<float>(rvq_dim, 0.0f));
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// FP64 oracle for synthetic Qwen3 (returns final RMSNorm hidden states [T, d])
std::vector<float> oracle_qwen3_hidden(const SynMossTtsModel & m, const std::vector<float> & embd_seq, int64_t T) {
    const int64_t d     = m.d;
    const int64_t H     = m.g_heads;
    const int64_t Hkv   = m.g_kv_heads;
    const int64_t D     = m.g_head_dim;
    const int64_t n_ff  = m.g_ffn;
    const double  scale = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<double> x(embd_seq.begin(), embd_seq.end());
    for (uint32_t il = 0; il < m.g_layers; ++il) {
        const auto & ly = m.qwen_layers[il];
        auto         h  = fp64_rmsnorm(x, T, d, ly.attn_norm, m.g_norm_eps);
        auto         q  = fp64_linear(h, T, d, ly.wq, nullptr, H * D);
        auto         k  = fp64_linear(h, T, d, ly.wk, nullptr, Hkv * D);
        auto         v  = fp64_linear(h, T, d, ly.wv, nullptr, Hkv * D);

        q = fp64_rmsnorm(q, T * H, D, ly.q_norm, m.g_norm_eps);
        k = fp64_rmsnorm(k, T * Hkv, D, ly.k_norm, m.g_norm_eps);
        fp64_rope_neox(q, T, H, D, m.g_rope);
        fp64_rope_neox(k, T, Hkv, D, m.g_rope);

        std::vector<double> attn(static_cast<size_t>(T * H * D), 0.0);
        const int64_t       rep = H / Hkv;
        for (int64_t h_idx = 0; h_idx < H; ++h_idx) {
            const int64_t kv_idx = h_idx / rep;
            for (int64_t tq = 0; tq < T; ++tq) {
                std::vector<double> scores(static_cast<size_t>(tq + 1), 0.0);
                double              mx = -std::numeric_limits<double>::infinity();
                for (int64_t tk = 0; tk <= tq; ++tk) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < D; ++j) {
                        dot += q[static_cast<size_t>((tq * H + h_idx) * D + j)] *
                               k[static_cast<size_t>((tk * Hkv + kv_idx) * D + j)];
                    }
                    scores[static_cast<size_t>(tk)] = dot * scale;
                    mx                              = std::max(mx, scores[static_cast<size_t>(tk)]);
                }
                double sum = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - mx);
                    sum += s;
                }
                for (int64_t j = 0; j < D; ++j) {
                    double acc = 0.0;
                    for (int64_t tk = 0; tk <= tq; ++tk) {
                        acc += (scores[static_cast<size_t>(tk)] / sum) *
                               v[static_cast<size_t>((tk * Hkv + kv_idx) * D + j)];
                    }
                    attn[static_cast<size_t>((tq * H + h_idx) * D + j)] = acc;
                }
            }
        }
        auto o = fp64_linear(attn, T, H * D, ly.wo, nullptr, d);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] += o[i];
        }

        auto h2   = fp64_rmsnorm(x, T, d, ly.ffn_norm, m.g_norm_eps);
        auto gate = fp64_linear(h2, T, d, ly.wgate, nullptr, n_ff);
        auto up   = fp64_linear(h2, T, d, ly.wup, nullptr, n_ff);
        for (size_t i = 0; i < gate.size(); ++i) {
            gate[i] = fp64_silu(gate[i]) * up[i];
        }
        auto ffn = fp64_linear(gate, T, n_ff, ly.wdown, nullptr, d);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] += ffn[i];
        }
    }

    auto out = fp64_rmsnorm(x, T, d, m.output_norm, m.g_norm_eps);
    std::vector<float> f32(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        f32[i] = static_cast<float>(out[i]);
    }
    return f32;
}

// FP64 oracle for synthetic N-layer RoPE-GPT2 Local Depth (returns hidden states [T, d])
std::vector<float> oracle_local_gpt2_hidden(const SynMossTtsModel & m, const std::vector<float> & embd_seq, int64_t T) {
    const int64_t d     = m.d;
    const int64_t H     = m.l_heads;
    const int64_t D     = m.l_head_dim;
    const int64_t n_ff  = m.l_ffn;
    const double  scale = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<double> x(embd_seq.begin(), embd_seq.end());
    if (m.l_rope_type == "none" && !m.local_pos_embd.empty()) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < d; ++j) {
                x[static_cast<size_t>(t * d + j)] += static_cast<double>(m.local_pos_embd[static_cast<size_t>(t * d + j)]);
            }
        }
    }
    for (uint32_t il = 0; il < m.l_layers; ++il) {
        const auto & ly  = m.local_layers[il];
        auto         h   = fp64_layernorm(x, T, d, ly.ln1_w, &ly.ln1_b, m.l_norm_eps);
        auto         qkv = fp64_linear(h, T, d, ly.c_attn_w, &ly.c_attn_b, 3 * d);

        std::vector<double> q(static_cast<size_t>(T * d));
        std::vector<double> k(static_cast<size_t>(T * d));
        std::vector<double> v(static_cast<size_t>(T * d));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < d; ++j) {
                q[static_cast<size_t>(t * d + j)] = qkv[static_cast<size_t>(t * 3 * d + j)];
                k[static_cast<size_t>(t * d + j)] = qkv[static_cast<size_t>(t * 3 * d + d + j)];
                v[static_cast<size_t>(t * d + j)] = qkv[static_cast<size_t>(t * 3 * d + 2 * d + j)];
            }
        }
        if (m.l_rope_type == "normal") {
            fp64_rope_normal(q, T, H, D, m.l_rope);
            fp64_rope_normal(k, T, H, D, m.l_rope);
        }

        std::vector<double> attn(static_cast<size_t>(T * d), 0.0);
        for (int64_t h_idx = 0; h_idx < H; ++h_idx) {
            for (int64_t tq = 0; tq < T; ++tq) {
                std::vector<double> scores(static_cast<size_t>(tq + 1), 0.0);
                double              mx = -std::numeric_limits<double>::infinity();
                for (int64_t tk = 0; tk <= tq; ++tk) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < D; ++j) {
                        dot += q[static_cast<size_t>((tq * H + h_idx) * D + j)] *
                               k[static_cast<size_t>((tk * H + h_idx) * D + j)];
                    }
                    scores[static_cast<size_t>(tk)] = dot * scale;
                    mx                              = std::max(mx, scores[static_cast<size_t>(tk)]);
                }
                double sum = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - mx);
                    sum += s;
                }
                for (int64_t j = 0; j < D; ++j) {
                    double acc = 0.0;
                    for (int64_t tk = 0; tk <= tq; ++tk) {
                        acc += (scores[static_cast<size_t>(tk)] / sum) *
                               v[static_cast<size_t>((tk * H + h_idx) * D + j)];
                    }
                    attn[static_cast<size_t>((tq * H + h_idx) * D + j)] = acc;
                }
            }
        }

        auto proj = fp64_linear(attn, T, d, ly.c_proj_w, &ly.c_proj_b, d);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] += proj[i];
        }

        auto h2 = fp64_layernorm(x, T, d, ly.ln2_w, &ly.ln2_b, m.l_norm_eps);
        auto ff = fp64_linear(h2, T, d, ly.fc_in_w, &ly.fc_in_b, n_ff);
        for (double & val : ff) {
            val = (m.l_act == "gelu_new") ? fp64_gelu_tanh(val) : fp64_silu(val);
        }
        auto ff_out = fp64_linear(ff, T, n_ff, ly.fc_out_w, &ly.fc_out_b, d);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] += ff_out[i];
        }
    }

    auto out = fp64_layernorm(x, T, d, m.local_lnf_w, &m.local_lnf_b, m.l_norm_eps);
    std::vector<float> f32(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        f32[i] = static_cast<float>(out[i]);
    }
    return f32;
}

// =============================================================================
// Test 1: src/models/qwen3.cpp skip-lm_head vs standard Qwen3 zero-regression
// =============================================================================

bool test_qwen3_skip_lm_head_and_standard_parity() {
    llama_backend_init();

    const SynMossTtsModel m = build_syn_moss_model(101, /*d=*/32, /*g_heads=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                   /*l_heads=*/2, /*n_vq=*/4);

    // 1a. Standard Qwen3 WITH explicit output.weight
    const std::string std_path  = make_temp_path("qwen3_std", ".gguf");
    const std::string tied_path = make_temp_path("qwen3_tied", ".gguf");
    const std::string skip_path = make_temp_path("qwen3_skip", ".gguf");
    TempFileGuard     g1(std_path), g2(tied_path), g3(skip_path);

    {
        SynWriteOpts o;
        o.include_output_weight = true;
        o.set_skip_lm_head      = false;
        o.include_moss_local    = false;
        CHECK(write_syn_moss_gguf(m, std_path, o), "write standard Qwen3 GGUF");
    }
    {
        SynWriteOpts o;
        o.include_output_weight = false;
        o.set_skip_lm_head      = false;
        o.include_moss_local    = false;
        CHECK(write_syn_moss_gguf(m, tied_path, o), "write tied Qwen3 GGUF");
    }
    {
        SynWriteOpts o;
        o.include_output_weight = false;
        o.set_skip_lm_head      = true;
        o.include_moss_local    = true;
        CHECK(write_syn_moss_gguf(m, skip_path, o), "write skip-lm_head Qwen3+MOSS GGUF");
    }

    // Prepare 4-token embedding sequence and compute independent FP64 oracle
    std::mt19937       rng(55);
    const int64_t      T        = 4;
    std::vector<float> embd_seq = rand_vec(rng, static_cast<size_t>(T * m.d), 0.3f);
    std::vector<float> ref_h    = oracle_qwen3_hidden(m, embd_seq, T);
    std::vector<float> ref_h_last(ref_h.end() - m.d, ref_h.end());

    // Helper to run Qwen3 with embeddings=true and extract last hidden state + optional logits
    auto run_qwen3 = [&](const std::string & path, bool partial_load, bool want_embd,
                         std::vector<float> & out_h_last, std::vector<float> * out_logits) -> bool {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 0;
        mp.partial_load       = partial_load;
        llama_model * model   = llama_model_load_from_file(path.c_str(), mp);
        if (!model) return false;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                = 64;
        cp.n_batch              = 16;
        cp.n_ubatch             = 16;
        cp.n_threads            = 2;
        cp.n_threads_batch      = 2;
        cp.embeddings           = want_embd;
        cp.pooling_type         = LLAMA_POOLING_TYPE_NONE;
        cp.attention_type       = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.type_k               = GGML_TYPE_F32;
        cp.type_v               = GGML_TYPE_F32;
        cp.no_perf              = true;

        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            llama_model_free(model);
            return false;
        }

        // Prefill first 3 tokens, then single-step decode token 3 (verifies KV cache + embeddings path)
        auto run_chunk = [&](const float * data, int32_t n_tok, int32_t pos0) -> bool {
            llama_batch b = llama_batch_init(n_tok, static_cast<int32_t>(m.d), 1);
            b.n_tokens    = n_tok;
            std::memcpy(b.embd, data, static_cast<size_t>(n_tok) * m.d * sizeof(float));
            for (int32_t i = 0; i < n_tok; ++i) {
                b.pos[i]       = pos0 + i;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 0;
                b.logits[i]    = 1;
            }
            const int rc = llama_decode(ctx, b);
            llama_batch_free(b);
            return rc == 0;
        };

        bool ok = run_chunk(embd_seq.data(), 3, 0) && run_chunk(embd_seq.data() + 3 * m.d, 1, 3);
        if (ok && want_embd) {
            const float * h = llama_get_embeddings_ith(ctx, -1);
            ok              = (h != nullptr);
            if (ok) out_h_last.assign(h, h + m.d);
        }
        if (ok && out_logits != nullptr) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            ok               = (lg != nullptr);
            if (ok) out_logits->assign(lg, lg + m.vocab_size);
        }
        llama_free(ctx);
        llama_model_free(model);
        return ok;
    };

    std::vector<float> h_std, logits_std;
    CHECK(run_qwen3(std_path, false, true, h_std, &logits_std), "standard Qwen3 failed");
    const Metrics m_std = compute_metrics(ref_h_last, h_std);
    std::printf("  [qwen3 standard vs FP64 oracle] cosine=%.7f max_abs_diff=%.3e (ref[0]=%.5f got[0]=%.5f)\n",
                m_std.cosine, m_std.max_abs_diff, ref_h_last[0], h_std[0]);
    CHECK(m_std.max_abs_diff < 1e-3 && m_std.cosine > 0.99999, "standard Qwen3 hidden state mismatch vs FP64 oracle");

    // Verify standard Qwen3 logits match ref_h_last @ output_w^T
    {
        std::vector<double> hd(ref_h_last.begin(), ref_h_last.end());
        auto                lg_d = fp64_linear(hd, 1, m.d, m.output_w, nullptr, m.vocab_size);
        std::vector<float>  ref_lg(lg_d.begin(), lg_d.end());
        const Metrics       mlg = compute_metrics(ref_lg, logits_std);
        CHECK(mlg.max_abs_diff < 5e-4 && mlg.cosine > 0.99999, "standard Qwen3 logits mismatch");
    }

    // 1b. Standard tied-embedding Qwen3 (no output.weight, no skip_lm_head) must still produce exact tied logits!
    std::vector<float> h_tied, logits_tied;
    CHECK(run_qwen3(tied_path, false, true, h_tied, &logits_tied), "standard tied Qwen3 failed");
    {
        std::vector<double> hd(ref_h_last.begin(), ref_h_last.end());
        auto                lg_d = fp64_linear(hd, 1, m.d, m.tok_embd, nullptr, m.vocab_size);
        std::vector<float>  ref_lg(lg_d.begin(), lg_d.end());
        const Metrics       mlg = compute_metrics(ref_lg, logits_tied);
        CHECK(mlg.max_abs_diff < 5e-4 && mlg.cosine > 0.99999, "standard tied Qwen3 logits mismatch");
    }

    // 1c. MOSS-TTS skip_lm_head Qwen3:
    //   - embeddings=false MUST fail closed (no null-pointer crash!)
    std::vector<float> dummy_h;
    CHECK(!run_qwen3(skip_path, true, false, dummy_h, nullptr),
          "skip-lm_head Qwen3 with embeddings=false must fail closed");

    //   - embeddings=true MUST succeed, skip lm_head (logits == nullptr), and match standard Qwen3 bit-for-bit!
    std::vector<float> h_skip;
    CHECK(run_qwen3(skip_path, true, true, h_skip, nullptr), "skip-lm_head Qwen3 with embeddings=true failed");
    const Metrics m_skip_vs_std = compute_metrics(h_std, h_skip);
    std::printf("  [qwen3 skip-lm_head vs standard] cosine=%.7f max_abs_diff=%.3e\n", m_skip_vs_std.cosine,
                m_skip_vs_std.max_abs_diff);
    CHECK(m_skip_vs_std.max_abs_diff < 1e-6, "skip-lm_head hidden state diverged from standard Qwen3");

    //   - Also verify token_embd.weight remains usable via token-ID batch input on CPU buffer
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 0;
        mp.partial_load       = true;
        llama_model * model   = llama_model_load_from_file(skip_path.c_str(), mp);
        CHECK(model != nullptr, "reload skip-lm_head model for token_embd check");

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                = 64;
        cp.n_batch              = 16;
        cp.n_threads            = 2;
        cp.embeddings           = true;
        cp.pooling_type         = LLAMA_POOLING_TYPE_NONE;
        cp.attention_type       = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.type_k               = GGML_TYPE_F32;
        cp.type_v               = GGML_TYPE_F32;
        cp.no_perf              = true;
        llama_context * ctx     = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr, "create skip-lm_head context");

        llama_batch b = llama_batch_init(2, 0, 1);
        b.n_tokens    = 2;
        b.token[0]    = 10;
        b.token[1]    = 20;
        b.pos[0]      = 0;
        b.pos[1]      = 1;
        b.n_seq_id[0] = 1;
        b.n_seq_id[1] = 1;
        b.seq_id[0][0] = 0;
        b.seq_id[1][0] = 0;
        b.logits[0]   = 1;
        b.logits[1]   = 1;
        CHECK(llama_decode(ctx, b) == 0, "token-id decode with CPU token_embd failed");
        CHECK(llama_get_logits_ith(ctx, -1) == nullptr, "skip-lm_head model must not expose logits buffer");
        const float * h_tok = llama_get_embeddings_ith(ctx, -1);
        CHECK(h_tok != nullptr, "missing embeddings from token-id decode");
        // Cross-check against FP64 oracle fed with tok_embd[10], tok_embd[20]
        std::vector<float> two_embd(2u * m.d);
        std::memcpy(two_embd.data(), m.tok_embd.data() + 10u * m.d, m.d * sizeof(float));
        std::memcpy(two_embd.data() + m.d, m.tok_embd.data() + 20u * m.d, m.d * sizeof(float));
        auto               ref_tok = oracle_qwen3_hidden(m, two_embd, 2);
        std::vector<float> got_tok(h_tok, h_tok + m.d);
        std::vector<float> ref_tok_last(ref_tok.end() - m.d, ref_tok.end());
        const Metrics      mtok = compute_metrics(ref_tok_last, got_tok);
        std::printf("  [qwen3 CPU token_embd vs oracle] cosine=%.7f max_abs_diff=%.3e\n", mtok.cosine, mtok.max_abs_diff);
        CHECK(mtok.max_abs_diff < 1e-3 && mtok.cosine > 0.99999, "CPU token_embd path mismatch vs oracle");

        llama_batch_free(b);

        // 1d. C-API exception safety: toggling llama_set_embeddings(ctx, false) on a skip-lm_head Qwen3
        //     must return a negative error code from llama_decode() / llama_encode() without throwing,
        //     and must recover cleanly upon restoring embeddings or embeddings_masked!
        {
            llama_memory_clear(llama_get_memory(ctx), true);
            auto make_tok_batch = [](const std::vector<llama_token> & toks, int32_t pos0,
                                     const std::vector<int8_t> & flags) -> llama_batch {
                llama_batch tb = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
                tb.n_tokens    = static_cast<int32_t>(toks.size());
                for (size_t i = 0; i < toks.size(); ++i) {
                    tb.token[i]    = toks[i];
                    tb.pos[i]      = pos0 + static_cast<int32_t>(i);
                    tb.n_seq_id[i] = 1;
                    tb.seq_id[i][0] = 0;
                    tb.logits[i]   = flags[i];
                }
                return tb;
            };

            // Warm up cached graph with n_tokens=1
            llama_batch b1 = make_tok_batch({ 10 }, 0, { 1 });
            CHECK(llama_decode(ctx, b1) == 0, "warmup decode before set_embeddings(false) failed");

            // Disable embeddings: both cached-shape (n=1), uncached-shape (n=3), and llama_encode() must return < 0
            llama_set_embeddings(ctx, false);
            llama_batch b1_next = make_tok_batch({ 11 }, 1, { 1 });
            llama_batch b3      = make_tok_batch({ 11, 12, 13 }, 1, { 1, 1, 1 });
            int32_t     rc_c1 = 0, rc_c3 = 0, rc_enc = 0;
            bool        threw = false;
            try {
                rc_c1  = llama_decode(ctx, b1_next);
                rc_c3  = llama_decode(ctx, b3);
                rc_enc = llama_encode(ctx, b1);
            } catch (...) {
                threw = true;
            }
            CHECK(!threw, "llama_decode/llama_encode must never throw C++ exception across extern C boundary");
            CHECK(rc_c1 < 0 && rc_c3 < 0 && rc_enc < 0,
                  "skip-lm_head Qwen3 with embeddings=false must return negative error codes");

            // Restore embeddings=true: decode recovers cleanly and KV was untouched by rejected calls!
            llama_set_embeddings(ctx, true);
            CHECK(llama_decode(ctx, b1_next) == 0, "decode failed after restoring set_embeddings(true)");
            CHECK(llama_get_embeddings_ith(ctx, 0) != nullptr, "missing embeddings after restoring set_embeddings(true)");

            // Switch to embeddings_masked=true (pooling=NONE) with cropped batch logits={0, 0, 1}
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_set_embeddings(ctx, false);
            llama_set_embeddings_masked(ctx, true);
            llama_batch b_crop = make_tok_batch({ 10, 20, 30 }, 0, { 0, 0, 1 });
            CHECK(llama_decode(ctx, b_crop) == 0, "cropped batch decode failed after set_embeddings_masked(true)");
            CHECK(llama_get_embeddings_ith(ctx, 0) == nullptr, "unflagged token must not expose embeddings in masked mode");
            const float * h_crop = llama_get_embeddings_ith(ctx, 2);
            CHECK(h_crop != nullptr, "flagged tail token missing embeddings in masked mode");
            std::vector<float> three_embd(3u * m.d);
            std::memcpy(three_embd.data(), m.tok_embd.data() + 10u * m.d, m.d * sizeof(float));
            std::memcpy(three_embd.data() + m.d, m.tok_embd.data() + 20u * m.d, m.d * sizeof(float));
            std::memcpy(three_embd.data() + 2u * m.d, m.tok_embd.data() + 30u * m.d, m.d * sizeof(float));
            auto               ref_three = oracle_qwen3_hidden(m, three_embd, 3);
            std::vector<float> got_crop(h_crop, h_crop + m.d);
            std::vector<float> ref_crop(ref_three.end() - m.d, ref_three.end());
            CHECK(compute_metrics(ref_crop, got_crop).max_abs_diff < 1e-3,
                  "cropped masked embeddings mismatch after set_embeddings toggle");

            // Backend sampler offload must be declined cleanly when Qwen3 has no output.weight (no t_logits abort).
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
            CHECK(!llama_set_sampler(ctx, 0, chain),
                  "backend sampler must be rejected on skip-lm_head Qwen3 without output.weight");
            llama_memory_clear(llama_get_memory(ctx), true);
            CHECK(llama_decode(ctx, b_crop) == 0, "decode failed after declined llama_set_sampler");
            llama_sampler_free(chain);

            llama_batch_free(b1);
            llama_batch_free(b1_next);
            llama_batch_free(b3);
            llama_batch_free(b_crop);
        }

        llama_free(ctx);
        llama_model_free(model);
    }

    std::printf("[PASS] test_qwen3_skip_lm_head_and_standard_parity\n");
    return true;
}

// =============================================================================
// Test 2: MossLocalDepth 13-step head_dim=80 RoPE NORMAL + F16 KV + Nano 3L gelu_new
// =============================================================================

bool test_local_depth_13step_and_nano_reuse() {
    // 2a. v1.5 geometry: head_dim=80 (d=160, h=2), 1L, SiLU, RoPE NORMAL base=1e6, 12 RVQ + independent binary head
    const SynMossTtsModel m    = build_syn_moss_model(202, /*d=*/160, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                      /*l_heads=*/2, /*n_vq=*/12, "silu");
    const std::string     path = make_temp_path("local_v15_d80", ".gguf");
    TempFileGuard         guard(path);
    CHECK(write_syn_moss_gguf(m, path), "write local v1.5 d80 GGUF");

    std::string err;

    // Strictly forbid Q8_0 / Q4_0 KV cache on head_dim=80!
    {
        MossLocalDepth       bad_kv;
        MossLocalDepthParams p_q8{};
        p_q8.kv_type = GGML_TYPE_Q8_0;
        CHECK(!bad_kv.load(path, p_q8, &err), "Q8_0 KV must be rejected fail-closed");
        MossLocalDepthParams p_q4{};
        p_q4.kv_type = GGML_TYPE_Q4_0;
        CHECK(!bad_kv.load(path, p_q4, &err), "Q4_0 KV must be rejected fail-closed");
    }

    // Verify both default F16 KV and high-precision F32 KV across 2 consecutive frames
    for (ggml_type kv_t : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        MossLocalDepth       local;
        MossLocalDepthParams params{};
        params.n_threads = 2;
        params.kv_type   = kv_t;
        CHECK(local.load(path, params, &err), "load MossLocalDepth failed: " + err);
        CHECK(local.active_kv_type() == kv_t, "active_kv_type mismatch");
        CHECK(local.config().head_dim == 80u, "expected head_dim=80");
        CHECK(local.config().max_seq_len == 13u, "expected 13 KV slots");

        std::mt19937 rng(303);
        for (int frame = 0; frame < 2; ++frame) {
            std::vector<float> h_g = rand_vec(rng, m.d, 0.35f);
            std::vector<float> seq_in = h_g;

            std::vector<float> text_logits, a0_logits, h_l0;
            CHECK(local.step_initial(h_g.data(), text_logits, a0_logits, &h_l0, &err), err);
            CHECK(local.kv_length() == 1, "expected kv_length==1 after step_initial");

            auto ref_h0 = oracle_local_gpt2_hidden(m, seq_in, 1);
            const Metrics hm0 = compute_metrics(ref_h0, h_l0);

            std::vector<double> ref_h0_d(ref_h0.begin(), ref_h0.end());
            auto                ref_tl_d = fp64_linear(ref_h0_d, 1, m.d, m.local_text_head_w, nullptr, 2);
            std::vector<float>  ref_tl(ref_tl_d.begin(), ref_tl_d.end());
            const Metrics       tlm = compute_metrics(ref_tl, text_logits);

            // Verify binary head is independent of tok_embd[asst_slot/aud_end]
            std::vector<float> emb_slice_w(2u * m.d);
            std::memcpy(emb_slice_w.data(), m.tok_embd.data() + static_cast<size_t>(m.asst_slot) * m.d, m.d * sizeof(float));
            std::memcpy(emb_slice_w.data() + m.d, m.tok_embd.data() + static_cast<size_t>(m.aud_end) * m.d, m.d * sizeof(float));
            auto               wrong_tl_d = fp64_linear(ref_h0_d, 1, m.d, emb_slice_w, nullptr, 2);
            std::vector<float> wrong_tl(wrong_tl_d.begin(), wrong_tl_d.end());
            CHECK(compute_metrics(wrong_tl, text_logits).max_abs_diff > 1e-2,
                  "local_text_lm_head must use independent weights, not embed_tokens slice");

            auto               ref_a0_d = fp64_linear(ref_h0_d, 1, m.d, m.audio_embd[0], nullptr, m.audio_vocab);
            std::vector<float> ref_a0(ref_a0_d.begin(), ref_a0_d.end());
            const Metrics      a0m = compute_metrics(ref_a0, a0_logits);

            const double tol = (kv_t == GGML_TYPE_F32) ? 1e-4 : 5e-3;
            CHECK(hm0.max_abs_diff < tol && hm0.cosine > 0.9999, "step 0 hidden mismatch");
            CHECK(tlm.max_abs_diff < tol && tlm.cosine > 0.9999, "step 0 binary text logits mismatch");
            CHECK(a0m.max_abs_diff < tol && a0m.cosine > 0.9999, "step 0 audio0 logits mismatch");

            int32_t prev_code = static_cast<int32_t>(
                std::distance(a0_logits.begin(), std::max_element(a0_logits.begin(), a0_logits.end())));

            double worst_cos  = std::min({ hm0.cosine, tlm.cosine, a0m.cosine });
            double worst_diff = std::max({ hm0.max_abs_diff, tlm.max_abs_diff, a0m.max_abs_diff });

            for (uint32_t ch = 1; ch < m.n_vq; ++ch) {
                // Append audio_embd[ch - 1][prev_code] to oracle sequence
                const float * row = m.audio_embd[ch - 1u].data() + static_cast<size_t>(prev_code) * m.d;
                seq_in.insert(seq_in.end(), row, row + m.d);

                std::vector<float> ak_logits, h_lk;
                CHECK(local.step_channel(ch, prev_code, ak_logits, &h_lk, &err), err);
                CHECK(local.kv_length() == static_cast<int64_t>(ch + 1u), "kv_length mismatch");

                auto               ref_all = oracle_local_gpt2_hidden(m, seq_in, static_cast<int64_t>(ch + 1u));
                std::vector<float> ref_hk(ref_all.end() - m.d, ref_all.end());
                const Metrics      hmk = compute_metrics(ref_hk, h_lk);

                std::vector<double> ref_hk_d(ref_hk.begin(), ref_hk.end());
                auto                ref_ak_d = fp64_linear(ref_hk_d, 1, m.d, m.audio_embd[ch], nullptr, m.audio_vocab);
                std::vector<float>  ref_ak(ref_ak_d.begin(), ref_ak_d.end());
                const Metrics       amk = compute_metrics(ref_ak, ak_logits);

                worst_cos  = std::min({ worst_cos, hmk.cosine, amk.cosine });
                worst_diff = std::max({ worst_diff, hmk.max_abs_diff, amk.max_abs_diff });
                CHECK(hmk.max_abs_diff < tol && hmk.cosine > 0.9999, "step k hidden mismatch");
                CHECK(amk.max_abs_diff < tol && amk.cosine > 0.9999, "step k audio logits mismatch");

                prev_code = static_cast<int32_t>(
                    std::distance(ak_logits.begin(), std::max_element(ak_logits.begin(), ak_logits.end())));
            }
            std::printf("  [local depth D=80 kv=%s frame=%d] 13-step worst_cos=%.7f worst_diff=%.3e\n",
                        ggml_type_name(kv_t), frame, worst_cos, worst_diff);
        }
    }

    // 2b. Multi-layer Nano-style reuse: 3L, gelu_new, mixed tied + untied audio head
    {
        SynMossTtsModel nano = build_syn_moss_model(205, /*d=*/64, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/3,
                                                    /*l_heads=*/4, /*n_vq=*/4, "gelu_new");
        nano.l_rope          = 10000.0f;
        std::mt19937 rng(206);
        nano.tied_audio[2]        = false;
        nano.audio_head_untied[2] = rand_vec(rng, static_cast<size_t>(nano.audio_vocab) * nano.d, 0.12f);

        const std::string npath = make_temp_path("local_nano_3l", ".gguf");
        TempFileGuard     gn(npath);
        CHECK(write_syn_moss_gguf(nano, npath), "write nano 3L GGUF");

        MossLocalDepth       local;
        MossLocalDepthParams p{};
        p.n_threads = 2;
        p.kv_type   = GGML_TYPE_F32;
        CHECK(local.load(npath, p, &err), "load nano 3L: " + err);

        // Compare stateless forward_hidden vs KV-cached forward_hidden vs FP64 oracle
        std::vector<float> seq = rand_vec(rng, static_cast<size_t>(4 * nano.d), 0.3f);
        auto               ref = oracle_local_gpt2_hidden(nano, seq, 4);
        std::vector<float> got_stateless;
        CHECK(local.forward_hidden(seq.data(), 4, false, got_stateless, &err), err);
        const Metrics nm_s = compute_metrics(ref, got_stateless);
        std::printf("  [nano 3L gelu_new vs FP64 oracle] cosine=%.7f max_abs_diff=%.3e\n", nm_s.cosine, nm_s.max_abs_diff);
        CHECK(nm_s.cosine > 0.99999 && nm_s.max_abs_diff < 2e-3, "nano 3L gelu_new stateless mismatch");

        local.reset_kv();
        std::vector<float> got_kv_a, got_kv_b;
        CHECK(local.forward_hidden(seq.data(), 2, true, got_kv_a, &err), err);
        CHECK(local.forward_hidden(seq.data() + 2 * nano.d, 2, true, got_kv_b, &err), err);
        std::vector<float> got_kv = got_kv_a;
        got_kv.insert(got_kv.end(), got_kv_b.begin(), got_kv_b.end());
        CHECK(compute_metrics(got_stateless, got_kv).max_abs_diff < 1e-5, "nano 3L gelu_new KV-cached vs stateless mismatch");

        // Verify untied channel 2 uses audio_head_untied[2] rather than audio_embd[2]
        std::vector<float> tl, a0, a1, a2, hl2;
        CHECK(local.step_initial(seq.data(), tl, a0, nullptr, &err), err);
        CHECK(local.step_channel(1, 3, a1, nullptr, &err), err);
        CHECK(local.step_channel(2, 5, a2, &hl2, &err), err);
        std::vector<double> hl2_d(hl2.begin(), hl2.end());
        auto                ref_u_d = fp64_linear(hl2_d, 1, nano.d, nano.audio_head_untied[2], nullptr, nano.audio_vocab);
        std::vector<float>  ref_u(ref_u_d.begin(), ref_u_d.end());
        CHECK(compute_metrics(ref_u, a2).max_abs_diff < 1e-4, "untied audio_lm_head.2 mismatch");
    }

    // 2c. Absolute position embeddings (rope_type="none") parity vs FP64 oracle + malformed I32 rejection
    {
        SynMossTtsModel abs_m = build_syn_moss_model(208, /*d=*/64, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                     /*l_heads=*/4, /*n_vq=*/4, "silu");
        abs_m.l_rope_type = "none";
        std::mt19937 rng(209);
        abs_m.local_pos_embd = rand_vec(rng, static_cast<size_t>(abs_m.l_max_seq) * abs_m.d, 0.15f);

        const std::string apath     = make_temp_path("local_abs_pos", ".gguf");
        const std::string apath_i32 = make_temp_path("local_abs_pos_i32", ".gguf");
        TempFileGuard     ga(apath), gai(apath_i32);
        CHECK(write_syn_moss_gguf(abs_m, apath), "write rope_type=none valid GGUF");
        {
            SynWriteOpts o;
            o.i32_position_embd = true;
            CHECK(write_syn_moss_gguf(abs_m, apath_i32, o), "write rope_type=none malformed I32 GGUF");
        }

        // Malformed GGML_TYPE_I32 position_embd.weight MUST fail closed at load() (no SIGABRT at compute!)
        {
            MossLocalDepth bad_pos;
            CHECK(!bad_pos.load(apath_i32, {}, &err),
                  "GGML_TYPE_I32 position_embd.weight must fail closed in load()");
        }

        // Valid rope_type="none" matches independent FP64 oracle across step 0 and step 1
        MossLocalDepth       local_abs;
        MossLocalDepthParams p{};
        p.n_threads = 2;
        p.kv_type   = GGML_TYPE_F32;
        CHECK(local_abs.load(apath, p, &err), "load rope_type=none valid model: " + err);
        std::vector<float> seq = rand_vec(rng, static_cast<size_t>(2 * abs_m.d), 0.25f);
        auto               ref = oracle_local_gpt2_hidden(abs_m, seq, 2);
        std::vector<float> got;
        CHECK(local_abs.forward_hidden(seq.data(), 2, false, got, &err), err);
        const Metrics am = compute_metrics(ref, got);
        std::printf("  [local depth rope_type=none vs FP64 oracle] cosine=%.7f max_abs_diff=%.3e\n",
                    am.cosine, am.max_abs_diff);
        CHECK(am.cosine > 0.99999 && am.max_abs_diff < 5e-4, "rope_type=none oracle mismatch");
    }

    std::printf("[PASS] test_local_depth_13step_and_nano_reuse\n");
    return true;
}

// =============================================================================
// Test 3: Templates, Reference Audio Preprocessing, Sampler, Repetition Penalty & WAV I/O
// =============================================================================

bool test_templates_sampler_refaudio_and_wav() {
    MossLocalDepthConfig cfg;
    cfg.n_vq                          = 12;
    cfg.audio_vocab_size              = 1024;
    cfg.audio_codebook_sizes.assign(12, 1024);
    cfg.audio_pad_token_id            = 1024;
    cfg.pad_token_id                  = 151643;
    cfg.im_start_token_id             = 151644;
    cfg.im_end_token_id               = 151645;
    cfg.audio_user_slot_token_id      = 151654;
    cfg.audio_assistant_slot_token_id = 151656;
    cfg.audio_start_token_id          = 151669;
    cfg.audio_end_token_id            = 151670;

    // Deterministic segment-recording mock tokenizer (1 token per byte + records exact segments!)
    std::vector<std::string> recorded_segments;
    auto mock_tok = [&](const std::string & s, std::vector<int32_t> & ids, std::string *) -> bool {
        recorded_segments.push_back(s);
        ids.clear();
        for (unsigned char c : s) {
            ids.push_back(static_cast<int32_t>(c));
        }
        return true;
    };

    std::string          err;
    std::vector<int32_t> ids;
    size_t               n_tok = 0;

    // 3a. Plain TTS with [pause 0.5s] and language="zh"
    {
        recorded_segments.clear();
        MossTtsPromptRequest req;
        req.mode     = MossTtsPromptMode::GENERATION;
        req.language = "zh";
        req.text     = "Hello [pause 0.5s] world.";
        CHECK(moss_tts::build_moss_tts_prompt_input_ids(cfg, req, mock_tok, ids, n_tok, &err), err);
        CHECK(ids.size() == n_tok * 13u, "prompt matrix column count mismatch");
        CHECK(ids[0] == 151644, "prompt must start with im_start");
        CHECK(ids[(n_tok - 1u) * 13u] == 151669, "generation prompt must end with audio_start");
        // Verify exact segment boundaries matching MossTTSLocalProcessor
        CHECK(recorded_segments.size() == 8u, "unexpected template segment count");
        CHECK(recorded_segments[0] == "user\n", "seg 0 mismatch");
        CHECK(recorded_segments[1] == "<user_inst>\n- Reference(s):\n", "seg 1 mismatch");
        CHECK(recorded_segments[2] == "None", "seg 2 mismatch");
        CHECK(recorded_segments[3] ==
                  "\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\nzh\n- Text:\n",
              "seg 3 mismatch");
        CHECK(recorded_segments[4] == "Hello [pause 0.5s] world.", "seg 4 mismatch");
        CHECK(recorded_segments[5] == "\n</user_inst>", "seg 5 mismatch");
        CHECK(recorded_segments[6] == "\n", "seg 6 mismatch");
        CHECK(recorded_segments[7] == "assistant\n", "seg 7 mismatch");
        // All audio columns must equal audio_pad (1024)
        for (size_t t = 0; t < n_tok; ++t) {
            for (size_t k = 1; k < 13; ++k) {
                CHECK(ids[t * 13u + k] == 1024, "plain TTS audio column must be audio_pad");
            }
        }
    }

    // 3b. Voice cloning with 2 references + instruction + tokens
    {
        recorded_segments.clear();
        MossTtsPromptRequest req;
        req.mode        = MossTtsPromptMode::GENERATION;
        req.language    = "en";
        req.instruction = "warm and clear";
        req.tokens      = 64;
        req.text        = "Clone test.";
        std::vector<int32_t> ref1(2u * 12u, 7);
        std::vector<int32_t> ref2(1u * 12u, 19);
        req.reference_audio_codes = { ref1, ref2 };
        CHECK(moss_tts::build_moss_tts_prompt_input_ids(cfg, req, mock_tok, ids, n_tok, &err), err);

        // Locate user audio slot rows (151654) and verify brackets <|audio_start|> ... <|audio_end|>
        size_t user_slot_rows = 0;
        size_t ref_starts     = 0;
        size_t ref_ends       = 0;
        for (size_t t = 0; t < n_tok; ++t) {
            const int32_t c0 = ids[t * 13u];
            if (c0 == 151654) {
                ++user_slot_rows;
                const int32_t expected_code = (user_slot_rows <= 2u) ? 7 : 19;
                for (size_t k = 1; k < 13; ++k) {
                    CHECK(ids[t * 13u + k] == expected_code, "reference audio code mismatch");
                }
            } else if (c0 == 151669) {
                ++ref_starts;
            } else if (c0 == 151670) {
                ++ref_ends;
            }
        }
        CHECK(user_slot_rows == 3u, "expected 3 reference audio rows");
        CHECK(ref_starts == 3u && ref_ends == 2u, "expected 2 reference spans + 1 trailing audio_start");
    }

    // 3c. Continuation mode appends assistant-slot rows after trailing <|audio_start|>
    {
        MossTtsPromptRequest req;
        req.mode                     = MossTtsPromptMode::CONTINUATION;
        req.language                 = "en";
        req.text                     = "Continue.";
        req.continuation_audio_codes = std::vector<int32_t>(3u * 12u, 42);
        CHECK(moss_tts::build_moss_tts_prompt_input_ids(cfg, req, mock_tok, ids, n_tok, &err), err);
        CHECK(ids[(n_tok - 4u) * 13u] == 151669, "continuation must have audio_start immediately before prompt audio");
        for (size_t r = n_tok - 3u; r < n_tok; ++r) {
            CHECK(ids[r * 13u] == 151656, "continuation row col 0 must be audio_assistant_slot");
            for (size_t k = 1; k < 13; ++k) {
                CHECK(ids[r * 13u + k] == 42, "continuation audio code mismatch");
            }
        }

        // Contradictory reference + continuation rejected fail-closed
        req.reference_audio_codes = { std::vector<int32_t>(12u, 1) };
        CHECK(!moss_tts::build_moss_tts_prompt_input_ids(cfg, req, mock_tok, ids, n_tok, &err),
              "contradictory reference+continuation must fail closed");
    }

    // 3d. Reference audio preprocessing (mono->stereo, resample 24k->48k, loudness norm [-3,+3] dB)
    {
        const size_t       n_24k = 240;
        std::vector<float> mono(n_24k);
        for (size_t i = 0; i < n_24k; ++i) {
            mono[i] = 0.01f * std::sin(static_cast<float>(i) * 0.1f); // Quiet (-43 dBFS -> clamped +3 dB gain!)
        }
        std::vector<float> stereo;
        size_t             out_n = 0;
        CHECK(moss_tts::prepare_reference_audio(mono.data(), 1, n_24k, 24000, 48000, stereo, out_n, -20.0f, -3.0f,
                                                3.0f, &err),
              err);
        CHECK(out_n == 480u && stereo.size() == 2u * 480u, "24k->48k stereo length mismatch");
        // Both channels must be identical for mono input
        for (size_t i = 0; i < out_n; ++i) {
            CHECK(stereo[i] == stereo[out_n + i], "mono-to-stereo duplication mismatch");
        }
        // Check exact +3 dB clamp (factor 10^(3/20) ~= 1.4125375)
        const double expected_scale = std::pow(10.0, 3.0 / 20.0);
        const float  peak_in        = 0.01f;
        float        peak_out       = 0.0f;
        for (float v : stereo) peak_out = std::max(peak_out, std::fabs(v));
        CHECK(std::fabs(peak_out - peak_in * expected_scale) < 2e-4, "loudness +3dB clamp gain mismatch");

        // NaN input rejected fail-closed
        mono[5] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!moss_tts::prepare_reference_audio(mono.data(), 1, n_24k, 24000, 48000, stereo, out_n, -20.0f, -3.0f,
                                                 3.0f, &err),
              "NaN reference audio must fail closed");
    }

    // 3e. Sampler: greedy, repetition penalty (pos/neg), top-k, top-p, deterministic seed, fail-closed
    {
        std::vector<float> logits = { 2.0f, 3.0f, -1.0f, 1.5f };
        std::mt19937_64    rng1(777), rng2(777);
        int32_t            tok = -1;

        CHECK(moss_tts::sample_next_token(logits.data(), logits.size(), false, 1.0f, 0, 1.0f, nullptr, 1.0f, rng1,
                                          tok, &err),
              err);
        CHECK(tok == 1, "greedy argmax mismatch");

        // Repetition penalty 2.0 on token 1 turns 3.0 -> 1.5, so token 0 (2.0) wins; duplicates in history don't double-penalize!
        std::vector<int32_t> hist = { 1, 1, 1, 2 };
        CHECK(moss_tts::sample_next_token(logits.data(), logits.size(), false, 1.0f, 0, 1.0f, &hist, 2.0f, rng1,
                                          tok, &err),
              err);
        CHECK(tok == 0, "repetition penalty failed to demote repeated token");

        // Deterministic stochastic sampling reproducibility
        std::vector<int32_t> s1, s2;
        for (int i = 0; i < 16; ++i) {
            int32_t t1 = -1, t2 = -1;
            CHECK(moss_tts::sample_next_token(logits.data(), logits.size(), true, 1.2f, 3, 0.85f, &hist, 1.2f, rng1,
                                              t1, &err),
                  err);
            CHECK(moss_tts::sample_next_token(logits.data(), logits.size(), true, 1.2f, 3, 0.85f, &hist, 1.2f, rng2,
                                              t2, &err),
                  err);
            s1.push_back(t1);
            s2.push_back(t2);
        }
        CHECK(s1 == s2, "deterministic seed sampling mismatch");

        // Fail-closed checks: NaN logits, zero temperature, top_p=0, penalty<=0
        std::vector<float> bad = logits;
        bad[2]                 = std::numeric_limits<float>::quiet_NaN();
        CHECK(!moss_tts::sample_next_token(bad.data(), bad.size(), false, 1.0f, 0, 1.0f, nullptr, 1.0f, rng1, tok, &err),
              "NaN logits must fail closed");
        CHECK(!moss_tts::sample_next_token(logits.data(), logits.size(), true, 0.0f, 0, 1.0f, nullptr, 1.0f, rng1, tok, &err),
              "temperature=0 with do_sample=true must fail closed");
        CHECK(!moss_tts::sample_next_token(logits.data(), logits.size(), true, 1.0f, 0, 0.0f, nullptr, 1.0f, rng1, tok, &err),
              "top_p=0 must fail closed");
        CHECK(!moss_tts::sample_next_token(logits.data(), logits.size(), false, 1.0f, 0, 1.0f, nullptr, -1.0f, rng1, tok, &err),
              "negative repetition_penalty must fail closed");
    }

    // 3f. 16-bit 48 kHz stereo WAV round-trip + fail-closed
    {
        const std::string wav_path = make_temp_path("stereo_48k", ".wav");
        TempFileGuard     gw(wav_path);
        const size_t      n_samps = 128;
        std::vector<float> pcm(2u * n_samps);
        for (size_t i = 0; i < n_samps; ++i) {
            pcm[i]           = 0.5f * std::sin(static_cast<float>(i) * 0.2f);
            pcm[n_samps + i] = -0.3f * std::cos(static_cast<float>(i) * 0.15f);
        }
        CHECK(moss_tts::write_wav_i16(wav_path, pcm.data(), 2, n_samps, 48000, &err), err);

        std::vector<float> read_pcm;
        uint32_t           r_ch = 0, r_sr = 0;
        size_t             r_n = 0;
        CHECK(moss_tts::read_wav_f32(wav_path, read_pcm, r_ch, r_n, r_sr, &err), err);
        CHECK(r_ch == 2u && r_sr == 48000u && r_n == n_samps, "WAV metadata mismatch after round-trip");
        CHECK(compute_metrics(pcm, read_pcm).max_abs_diff < 1e-4, "WAV 16-bit PCM round-trip drift");

        // NaN write and byte_rate overflow rejected fail-closed
        CHECK(!moss_tts::write_wav_i16(wav_path, pcm.data(), 2, n_samps, std::numeric_limits<uint32_t>::max(), &err),
              "WAV byte_rate overflow must fail closed");
        pcm[10] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!moss_tts::write_wav_i16(wav_path, pcm.data(), 2, n_samps, 48000, &err), "NaN WAV write must fail closed");

        // Legal RIFF/WAVE where 'data' chunk precedes 'fmt ' chunk must parse cleanly
        const std::string rev_wav = make_temp_path("rev_chunk_order", ".wav");
        TempFileGuard     grw(rev_wav);
        {
            std::vector<uint8_t> raw;
            auto push_u16 = [&](uint16_t v) {
                raw.push_back(static_cast<uint8_t>(v & 0xFFu));
                raw.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            };
            auto push_u32 = [&](uint32_t v) {
                raw.push_back(static_cast<uint8_t>(v & 0xFFu));
                raw.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
                raw.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
                raw.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            };
            const uint32_t data_bytes = 8u; // 2 stereo frames
            raw.insert(raw.end(), { 'R', 'I', 'F', 'F' });
            push_u32(4u + (8u + data_bytes) + (8u + 16u));
            raw.insert(raw.end(), { 'W', 'A', 'V', 'E' });
            // data chunk FIRST
            raw.insert(raw.end(), { 'd', 'a', 't', 'a' });
            push_u32(data_bytes);
            push_u16(16384u);                       // frame 0 L = +0.5
            push_u16(static_cast<uint16_t>(-8192)); // frame 0 R = -0.25
            push_u16(static_cast<uint16_t>(-16384));// frame 1 L = -0.5
            push_u16(8192u);                        // frame 1 R = +0.25
            // fmt chunk SECOND
            raw.insert(raw.end(), { 'f', 'm', 't', ' ' });
            push_u32(16u);
            push_u16(1u);     // PCM
            push_u16(2u);     // stereo
            push_u32(48000u); // sample rate
            push_u32(48000u * 4u);
            push_u16(4u);
            push_u16(16u);
            std::ofstream ofs(rev_wav, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
        }
        std::vector<float> rev_pcm;
        uint32_t           rev_ch = 0, rev_sr = 0;
        size_t             rev_n = 0;
        CHECK(moss_tts::read_wav_f32(rev_wav, rev_pcm, rev_ch, rev_n, rev_sr, &err),
              "WAV with data chunk before fmt chunk failed: " + err);
        CHECK(rev_ch == 2u && rev_sr == 48000u && rev_n == 2u && rev_pcm.size() == 4u,
              "reversed-chunk WAV dimensions mismatch");
        CHECK(std::fabs(rev_pcm[0] - 0.5f) < 1e-4f && std::fabs(rev_pcm[2] + 0.25f) < 1e-4f,
              "reversed-chunk WAV PCM values mismatch");
    }

    std::printf("[PASS] test_templates_sampler_refaudio_and_wav\n");
    return true;
}

// =============================================================================
// Test 4: End-to-End Synthetic MossTtsRuntime (TTS, Voice Clone, Continuation, Stream & Cancel)
// =============================================================================

bool test_end_to_end_synthetic_runtime() {
    SynMossTtsModel m = build_syn_moss_model(404, /*d=*/160, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                             /*l_heads=*/2, /*n_vq=*/12, "silu");
    const std::string tts_path   = make_temp_path("e2e_tts", ".gguf");
    const std::string codec_path = make_temp_path("e2e_codec", ".gguf");
    const std::string out_wav    = make_temp_path("e2e_out", ".wav");
    const std::string ref_wav    = make_temp_path("e2e_ref", ".wav");
    TempFileGuard     g1(tts_path), g2(codec_path), g3(out_wav), g4(ref_wav);

    CHECK(write_syn_moss_gguf(m, tts_path), "write e2e TTS GGUF");
    CHECK(write_syn_codec_gguf(405, m.n_vq, m.audio_vocab, codec_path), "write e2e unified codec GGUF");

    MossTtsRuntime       rt;
    MossTtsRuntimeParams rp{};
    rp.n_threads = 2;
    rp.n_ctx     = 128;
    rp.n_batch   = 32;
    rp.n_ubatch  = 32;
    std::string err;
    CHECK(rt.load(tts_path, codec_path, "", rp, &err), "runtime load failed: " + err);
    CHECK(rt.is_loaded() && rt.has_audio_decoder() && rt.has_audio_encoder(), "unified codec roles check");

    // 4a. Plain TTS end-to-end streaming synthesis -> 48 kHz stereo WAV
    MossTtsPromptRequest req;
    req.mode     = MossTtsPromptMode::GENERATION;
    req.language = "en";
    req.text     = "Hello [pause 0.5s] world!";

    MossTtsSamplingParams sp;
    sp.do_sample          = false;
    sp.max_new_frames     = 5;
    sp.min_new_frames     = 5;
    sp.first_chunk_frames = 2;
    sp.chunk_frames       = 2;
    sp.decode_audio       = true;
    sp.capture_trace      = true;

    size_t                 chunk_calls = 0;
    size_t                 chunk_samps = 0;
    bool                   saw_final   = false;
    MossTtsSynthesisResult res;
    CHECK(rt.synthesize(
              req, sp, res,
              [&](const float *, uint32_t ch, size_t ns, bool is_final) {
                  ++chunk_calls;
                  chunk_samps += ns;
                  if (is_final) saw_final = true;
                  return ch == 2u;
              },
              nullptr, &err),
          "e2e synthesis failed: " + err);
    CHECK(res.generated_frames == 5u, "expected 5 generated frames");
    CHECK(res.generated_codes.size() == 5u * 12u, "generated_codes size mismatch");
    CHECK(res.sample_rate == 48000u && res.num_channels == 2u, "output audio format must be 48kHz stereo");
    CHECK(res.num_samples_per_channel == 5u * 16u, "decoded sample count mismatch");
    CHECK(chunk_calls == 3u && chunk_samps == res.num_samples_per_channel && saw_final, "streaming chunk count mismatch");
    CHECK(res.global_hidden_states.size() == 5u * m.d, "captured global hidden size mismatch");
    CHECK(res.local_text_logits.size() == 5u * 2u, "captured local text logits size mismatch");
    CHECK(res.local_audio_logits.size() == 5u * 12u * m.audio_vocab, "captured local audio logits size mismatch");

    // Verify all decoded PCM samples are finite and WAV round-trips cleanly
    for (float v : res.pcm_planar) {
        CHECK(std::isfinite(v), "non-finite decoded PCM sample");
    }
    CHECK(moss_tts::write_wav_i16(out_wav, res.pcm_planar.data(), res.num_channels, res.num_samples_per_channel,
                                  res.sample_rate, &err),
          err);
    std::vector<float> verify_pcm;
    uint32_t           v_ch = 0, v_sr = 0;
    size_t             v_n = 0;
    CHECK(moss_tts::read_wav_f32(out_wav, verify_pcm, v_ch, v_n, v_sr, &err), err);
    CHECK(v_ch == 2u && v_sr == 48000u && v_n == res.num_samples_per_channel, "synthesized WAV header invalid");

    // 4b. Voice cloning + continuation from a reference WAV file
    {
        std::vector<float> ref_pcm(64u, 0.0f);
        for (size_t i = 0; i < ref_pcm.size(); ++i) {
            ref_pcm[i] = 0.2f * std::sin(static_cast<float>(i) * 0.3f);
        }
        CHECK(moss_tts::write_wav_i16(ref_wav, ref_pcm.data(), 1, ref_pcm.size(), 48000, &err), err);

        std::vector<int32_t> ref_codes;
        size_t               ref_frames = 0;
        CHECK(rt.encode_reference_wav_file(ref_wav, ref_codes, ref_frames, &err), "encode ref wav failed: " + err);
        CHECK(ref_frames == 4u && ref_codes.size() == 4u * 12u, "encoded ref frame count mismatch");

        MossTtsPromptRequest clone_req = req;
        clone_req.reference_audio_codes = { ref_codes };
        MossTtsSynthesisResult clone_res;
        sp.max_new_frames = 2;
        sp.min_new_frames = 2;
        sp.capture_trace  = false;
        CHECK(rt.synthesize(clone_req, sp, clone_res, nullptr, nullptr, &err), "voice clone synthesis failed: " + err);
        CHECK(clone_res.generated_frames == 2u && !clone_res.pcm_planar.empty(), "voice clone output invalid");

        MossTtsPromptRequest cont_req;
        cont_req.mode                     = MossTtsPromptMode::CONTINUATION;
        cont_req.language                 = "en";
        cont_req.text                     = "Continue!";
        cont_req.continuation_audio_codes = ref_codes;
        MossTtsSynthesisResult cont_res;
        CHECK(rt.synthesize(cont_req, sp, cont_res, nullptr, nullptr, &err), "continuation synthesis failed: " + err);
        CHECK(cont_res.generated_frames == 2u && !cont_res.pcm_planar.empty(), "continuation output invalid");
    }

    // 4c. Cancellation via cancel_cb (mid-generation) and via chunk_cb returning false
    {
        int                    checks = 0;
        MossTtsSynthesisResult c_res;
        sp.max_new_frames = 6;
        sp.min_new_frames = 6;
        CHECK(rt.synthesize(
                  req, sp, c_res, nullptr,
                  [&]() {
                      ++checks;
                      return checks >= 3; // cancel after prefill + 1st frame
                  },
                  &err),
              "cancel_cb synthesis should return true cleanly: " + err);
        CHECK(c_res.cancelled && c_res.generated_frames < 6u, "expected mid-generation cancellation");

        // Cancel via chunk_cb returning false on first chunk
        MossTtsSynthesisResult cb_res;
        CHECK(rt.synthesize(
                  req, sp, cb_res, [](const float *, uint32_t, size_t, bool) { return false; }, nullptr, &err),
              "chunk_cb cancel should return true cleanly: " + err);
        CHECK(cb_res.cancelled && cb_res.generated_frames == 2u, "expected cancellation after first chunk");

        // Subsequent clean run must recover completely without stale state!
        MossTtsSynthesisResult after_res;
        sp.max_new_frames = 2;
        sp.min_new_frames = 2;
        CHECK(rt.synthesize(req, sp, after_res, nullptr, nullptr, &err), "post-cancel synthesis failed: " + err);
        CHECK(!after_res.cancelled && after_res.generated_frames == 2u, "post-cancel synthesis invalid");
    }

    std::printf("[PASS] test_end_to_end_synthetic_runtime\n");
    return true;
}

// =============================================================================
// Test 5: Adversarial Fail-Closed, Corruption, Non-Finite, Transactions, Moved-From & MockAccel
// =============================================================================

bool test_adversarial_fail_closed_and_transactions() {
    const SynMossTtsModel m    = build_syn_moss_model(505, /*d=*/160, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                      /*l_heads=*/2, /*n_vq=*/12, "silu");
    const std::string     good = make_temp_path("adv_good", ".gguf");
    TempFileGuard         gg(good);
    CHECK(write_syn_moss_gguf(m, good), "write adv_good GGUF");

    std::string err;

    // 5a. Corrupted / invalid / non-finite GGUF variants must all fail closed at load()
    {
        auto expect_load_fail = [&](const std::string & tag, const SynWriteOpts & o) -> bool {
            const std::string p = make_temp_path("adv_bad_" + tag, ".gguf");
            TempFileGuard     gt(p);
            CHECK(write_syn_moss_gguf(m, p, o), "write bad GGUF " + tag);
            MossLocalDepth ld;
            CHECK(!ld.load(p, {}, &err), "expected MossLocalDepth::load failure for " + tag);
            MossTtsRuntime rt;
            CHECK(!rt.load(p, "", "", {}, &err), "expected MossTtsRuntime::load failure for " + tag);
            return true;
        };

        SynWriteOpts o1;
        o1.bad_schema = true;
        CHECK(expect_load_fail("bad_schema", o1), "bad_schema");

        SynWriteOpts o2;
        o2.missing_local_head = true;
        CHECK(expect_load_fail("missing_local_head", o2), "missing_local_head");

        SynWriteOpts o3;
        o3.nan_in_local_weight = true;
        CHECK(expect_load_fail("nan_f32_weight", o3), "nan_f32_weight");

        SynWriteOpts o4;
        o4.inf_in_audio_embd = true;
        CHECK(expect_load_fail("inf_audio_embd", o4), "inf_audio_embd");

        SynWriteOpts o5;
        o5.f16_nan_in_local_w = true;
        CHECK(expect_load_fail("f16_qnan_weight", o5), "f16_qnan_weight");

        SynWriteOpts o6;
        o6.bf16_inf_in_local_w = true;
        CHECK(expect_load_fail("bf16_inf_weight", o6), "bf16_inf_weight");

        SynWriteOpts o7;
        o7.bad_head_dim_meta = true;
        CHECK(expect_load_fail("bad_head_dim", o7), "bad_head_dim");

        // Truncated GGUF
        const std::string trunc = make_temp_path("adv_trunc", ".gguf");
        TempFileGuard     gtr(trunc);
        {
            std::ifstream in(good, std::ios::binary);
            std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            CHECK(bytes.size() > 1024u, "good gguf too small");
            std::ofstream out(trunc, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 512u));
        }
        MossLocalDepth ld;
        CHECK(!ld.load(trunc, {}, &err), "truncated GGUF must fail closed");
    }

    // 5b. Atomic reload + moved-from safety (UBSan/ASan clean on all public methods)
    {
        MossLocalDepth ld;
        CHECK(ld.load(good, {}, &err), err);
        CHECK(!ld.load("/nonexistent_moss_tts_file.gguf", {}, &err), "bad reload must fail");
        CHECK(ld.is_loaded() && ld.config().head_dim == 80u, "failed reload must preserve live MossLocalDepth");

        MossLocalDepth moved = std::move(ld);
        CHECK(moved.is_loaded(), "moved-to MossLocalDepth must be loaded");
        CHECK(!ld.is_loaded() && ld.kv_length() == 0 && !ld.is_kv_poisoned(), "moved-from accessors must be safe");
        CHECK(ld.config().block_count == 0, "moved-from config() must return empty default");
        ld.reset_kv();
        ld.unload();
        std::vector<float> dummy_a, dummy_b;
        CHECK(!ld.step_initial(dummy_a.data(), dummy_a, dummy_b, nullptr, &err), "moved-from step_initial must fail");
        CHECK(!ld.step_channel(1, 0, dummy_a, nullptr, &err), "moved-from step_channel must fail");
        CHECK(!ld.forward_hidden(dummy_a.data(), 1, false, dummy_b, &err), "moved-from forward_hidden must fail");
        CHECK(!ld.lookup_audio_embedding(0, 0, dummy_a, &err), "moved-from lookup must fail");
        // Revive moved-from instance via load()
        CHECK(ld.load(good, {}, &err), "moved-from MossLocalDepth revival failed: " + err);

        MossTtsRuntime rt;
        MossTtsRuntimeParams rp{};
        rp.n_threads = 2;
        rp.n_ctx     = 64;
        rp.n_batch   = 16;
        CHECK(rt.load(good, "", "", rp, &err), err);
        CHECK(!rt.load("/nonexistent_moss_tts_file.gguf", "", "", rp, &err), "bad runtime reload must fail");
        CHECK(rt.is_loaded() && rt.global_hidden_size() == m.d, "failed runtime reload must preserve live state");

        MossTtsRuntime rt_moved = std::move(rt);
        CHECK(rt_moved.is_loaded() && !rt.is_loaded() && !rt.has_audio_decoder() && !rt.has_audio_encoder(),
              "moved-from runtime accessors must be safe");
        CHECK(rt.global_hidden_size() == 0u && rt.vocab_size() == 0, "moved-from runtime dims must be 0");
        std::vector<int32_t> tids;
        CHECK(!rt.tokenize_text("hi", tids, &err), "moved-from tokenize must fail");
        MossTtsSynthesisResult sres;
        CHECK(!rt.synthesize_from_input_ids(nullptr, 0, {}, sres, nullptr, nullptr, &err), "moved-from synth must fail");
        rt.unload();
        CHECK(rt.load(good, "", "", rp, &err), "moved-from MossTtsRuntime revival failed: " + err);
    }

    // 5c. Runtime non-finite input, out-of-order step_channel, out-of-range codes, and MockAccel fault poisoning
    {
        MockAccelBackend     mock_be;
        MossLocalDepth       local;
        MossLocalDepthParams p{};
        p.n_threads = 2;
        p.backend   = mock_be.handle();
        p.kv_type   = GGML_TYPE_F16;
        CHECK(local.load(good, p, &err), "load MossLocalDepth on MockAccelBackend: " + err);

        std::vector<float> hg(m.d, 0.1f);
        std::vector<float> tl, a0, a1;

        // Non-finite h_g must fail before mutating KV state
        std::vector<float> nan_hg = hg;
        nan_hg[0]                 = std::numeric_limits<float>::quiet_NaN();
        CHECK(!local.step_initial(nan_hg.data(), tl, a0, nullptr, &err), "NaN h_g must fail closed");

        // Out-of-order step_channel(1) before step_initial must fail
        CHECK(!local.step_channel(1, 0, a1, nullptr, &err), "step_channel before step_initial must fail");

        // Run step_initial cleanly (call #1), then inject backend failure on call #2 (step_channel(1))
        mock_be.compute_calls = 0;
        mock_be.fail_on_call  = 2;
        CHECK(local.step_initial(hg.data(), tl, a0, nullptr, &err), "step_initial call #1 failed: " + err);
        CHECK(!local.step_channel(1, 0, a1, nullptr, &err), "injected backend failure must fail step_channel(1)");
        CHECK(local.is_kv_poisoned(), "mid-frame backend failure must poison Local Depth KV state");

        // Subsequent step_channel must stay fail-closed even after backend recovers!
        mock_be.fail_on_call = 0;
        CHECK(!local.step_channel(1, 0, a1, nullptr, &err), "poisoned KV state must reject step_channel");

        // Stateless forward_hidden(use_kv=false) remains isolated and succeeds while KV is poisoned!
        std::vector<float> st_out;
        CHECK(local.forward_hidden(hg.data(), 1, false, st_out, &err), "stateless forward must ignore KV poison");

        // Out-of-range prev_audio_code rejected even after reset_kv + step_initial
        local.reset_kv();
        CHECK(!local.is_kv_poisoned() && local.kv_length() == 0, "reset_kv must clear poison");
        CHECK(local.step_initial(hg.data(), tl, a0, nullptr, &err), err);
        CHECK(!local.step_channel(1, static_cast<int32_t>(m.audio_vocab), a1, nullptr, &err),
              "out-of-range prev_audio_code must fail closed");
        // Huge n_tokens with non-zero kv_len must fail closed without signed integer overflow (UBSan).
        CHECK(!local.forward_hidden(hg.data(), std::numeric_limits<int64_t>::max(), true, st_out, &err),
              "INT64_MAX n_tokens with active KV must fail closed without signed overflow");
        CHECK(local.step_channel(1, 0, a1, nullptr, &err), "valid step_channel after rejected OOB code failed: " + err);

        // Explicit external CPU backend should run cleanly without forcing ggml_backend_sched.
        {
            ggml_backend_t ext_cpu = ggml_backend_cpu_init();
            CHECK(ext_cpu != nullptr, "ggml_backend_cpu_init failed");
            ggml_backend_cpu_set_n_threads(ext_cpu, 2);
            MossLocalDepth       cpu_ld;
            MossLocalDepthParams cp{};
            cp.n_threads = 2;
            cp.backend   = ext_cpu;
            cp.kv_type   = GGML_TYPE_F16;
            const bool loaded_ok = cpu_ld.load(good, cp, &err);
            const bool step_ok   = loaded_ok && cpu_ld.step_initial(hg.data(), tl, a0, nullptr, &err);
            cpu_ld.unload();
            ggml_backend_free(ext_cpu);
            CHECK(loaded_ok, "load MossLocalDepth on explicit CPU backend failed: " + err);
            CHECK(step_ok, "step_initial on explicit CPU backend failed: " + err);
        }

        // Deep 12-layer Nano-style stack on MockAccelBackend (tests dynamic ggml_backend_sched sizing)
        SynMossTtsModel deep = build_syn_moss_model(509, /*d=*/64, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/12,
                                                    /*l_heads=*/4, /*n_vq=*/4, "gelu_new");
        const std::string dp = make_temp_path("adv_deep12", ".gguf");
        TempFileGuard     gdp(dp);
        CHECK(write_syn_moss_gguf(deep, dp), "write deep 12L GGUF");
        MossLocalDepth deep_ld;
        CHECK(deep_ld.load(dp, p, &err), "load deep 12L on MockAccelBackend: " + err);
        std::vector<float> dh(deep.d, 0.05f);
        CHECK(deep_ld.step_initial(dh.data(), tl, a0, nullptr, &err), "deep 12L step_initial failed: " + err);
        CHECK(deep_ld.step_channel(1, 0, a1, nullptr, &err), "deep 12L step_channel(1) failed: " + err);
    }

    // 5d. Codec ABI fail-closed checks at MossTtsRuntime::load() (4ch encoder, unified 4ch, codebook mismatch)
    {
        const std::string enc4_path     = make_temp_path("adv_enc4ch", ".gguf");
        const std::string unified4_path = make_temp_path("adv_uni4ch", ".gguf");
        const std::string dec16_path    = make_temp_path("adv_dec_cb16", ".gguf");
        const std::string enc64_path    = make_temp_path("adv_enc_cb64", ".gguf");
        TempFileGuard     ge4(enc4_path), gu4(unified4_path), gd16(dec16_path), ge64(enc64_path);

        CHECK(write_syn_codec_gguf(520, m.n_vq, m.audio_vocab, enc4_path, /*num_channels=*/4u, "encoder"),
              "write 4ch encoder GGUF");
        CHECK(write_syn_codec_gguf(521, m.n_vq, m.audio_vocab, unified4_path, /*num_channels=*/4u, "unified"),
              "write 4ch unified GGUF");
        CHECK(write_syn_codec_gguf(522, m.n_vq, /*cb_size=*/16u, dec16_path, /*num_channels=*/2u, "decoder"),
              "write cb=16 decoder GGUF");
        CHECK(write_syn_codec_gguf(523, m.n_vq, /*cb_size=*/64u, enc64_path, /*num_channels=*/2u, "encoder"),
              "write cb=64 encoder GGUF");

        MossTtsRuntime       rt;
        MossTtsRuntimeParams rp{};
        rp.n_threads = 2;
        rp.n_ctx     = 64;
        rp.n_batch   = 16;

        CHECK(!rt.load(good, "", enc4_path, rp, &err),
              "4-channel encoder must be rejected at load() to prevent stereo heap overflow");
        CHECK(!rt.load(good, unified4_path, "", rp, &err),
              "4-channel unified codec (shared encoder) must be rejected at load()");
        CHECK(!rt.load(good, dec16_path, "", rp, &err),
              "decoder with codebook_size < tts audio_vocab must be rejected at load()");
        CHECK(!rt.load(good, "", enc64_path, rp, &err),
              "encoder with codebook_size > tts audio_vocab must be rejected at load()");
    }

    // 5e. Unconditional min_new_frames enforcement (extreme negative continue logit & huge temperature)
    //     + transactional out_result cleanliness on mid-synthesis fault & subsequent recovery
    {
        SynMossTtsModel m_eos = build_syn_moss_model(530, /*d=*/160, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                     /*l_heads=*/2, /*n_vq=*/4, "silu");
        // Zero weight + extreme bias forces text_logits = [-1e35f, +100.0f] (previously bypassed -1e30f suppression!)
        std::fill(m_eos.local_text_head_w.begin(), m_eos.local_text_head_w.end(), 0.0f);
        m_eos.local_text_head_b = { -1e35f, 100.0f };

        const std::string eos_tts   = make_temp_path("adv_eos_tts", ".gguf");
        const std::string eos_codec = make_temp_path("adv_eos_codec", ".gguf");
        TempFileGuard     ge1(eos_tts), ge2(eos_codec);
        CHECK(write_syn_moss_gguf(m_eos, eos_tts), "write extreme-EOS TTS GGUF");
        CHECK(write_syn_codec_gguf(531, m_eos.n_vq, m_eos.audio_vocab, eos_codec), "write codec GGUF");

        MossTtsRuntime       rt_eos;
        MossTtsRuntimeParams rp{};
        rp.n_threads = 2;
        rp.n_ctx     = 64;
        rp.n_batch   = 16;
        CHECK(rt_eos.load(eos_tts, eos_codec, "", rp, &err), err);

        MossTtsPromptRequest req;
        req.mode     = MossTtsPromptMode::GENERATION;
        req.language = "en";
        req.text     = "min frames guard";

        // Greedy with text_logits[0] = -1e35f MUST still emit 4 frames before EOS on frame 4
        MossTtsSamplingParams sp;
        sp.do_sample      = false;
        sp.min_new_frames = 4;
        sp.max_new_frames = 5;
        sp.decode_audio   = false;
        MossTtsSynthesisResult res;
        CHECK(rt_eos.synthesize(req, sp, res, nullptr, nullptr, &err), "greedy min_new_frames synth failed: " + err);
        CHECK(res.generated_frames == 4u && res.stopped_by_eos,
              "greedy min_new_frames guard bypassed under extreme negative continue logit");

        // Stochastic with huge text_temperature = 1e30f across 20 seeds MUST never bypass min_new_frames=4
        SynMossTtsModel m_hi = build_syn_moss_model(532, /*d=*/160, /*g_h=*/4, /*g_kv=*/2, /*l_layers=*/1,
                                                    /*l_heads=*/2, /*n_vq=*/4, "silu");
        std::fill(m_hi.local_text_head_w.begin(), m_hi.local_text_head_w.end(), 0.0f);
        m_hi.local_text_head_b = { 0.5f, 0.0f };
        const std::string hi_tts = make_temp_path("adv_hitemp_tts", ".gguf");
        TempFileGuard     gh1(hi_tts);
        CHECK(write_syn_moss_gguf(m_hi, hi_tts), "write high-temp TTS GGUF");

        MockAccelBackend mock_be;
        rp.local_backend = mock_be.handle();
        MossTtsRuntime rt_hi;
        CHECK(rt_hi.load(hi_tts, eos_codec, "", rp, &err), "load high-temp runtime on MockAccelBackend: " + err);

        sp.do_sample        = true;
        sp.text_temperature = 1e30f;
        sp.audio_temperature = 1.0f;
        sp.min_new_frames   = 4;
        sp.max_new_frames   = 4;
        sp.decode_audio     = false;
        for (uint64_t seed = 0; seed < 20; ++seed) {
            sp.seed = seed;
            CHECK(rt_hi.synthesize(req, sp, res, nullptr, nullptr, &err), "high-temp synth failed: " + err);
            CHECK(res.generated_frames == 4u && !res.stopped_by_eos,
                  "high-temperature sampling bypassed min_new_frames=4");
        }

        // Mid-synthesis fault injection on Frame 1 (after Frame 0 succeeded): out_result MUST be completely clean,
        // and subsequent retry after clearing fault MUST succeed with full decoded stereo PCM!
        sp.do_sample          = false;
        sp.min_new_frames     = 4;
        sp.max_new_frames     = 4;
        sp.first_chunk_frames = 2;
        sp.chunk_frames       = 2;
        sp.decode_audio       = true;

        // 4 RVQ channels -> 4 Local Depth backend computes per frame; call #5 is Frame 1 step_initial.
        mock_be.compute_calls = 0;
        mock_be.fail_on_call  = 5;
        res.generated_frames  = 99u; // sentinel verifying caller output is wiped on failure
        CHECK(!rt_hi.synthesize(req, sp, res, nullptr, nullptr, &err),
              "mid-synthesis injected Local Depth fault must return false");
        CHECK(res.generated_frames == 0u && res.generated_codes.empty() && res.pcm_planar.empty() &&
                  res.prompt_input_ids.empty() && !res.stopped_by_eos && !res.cancelled,
              "failed mid-synthesis must leave out_result cleanly empty (no half-written residue)");

        // Clear fault and retry -> must recover cleanly
        mock_be.fail_on_call = 0;
        CHECK(rt_hi.synthesize(req, sp, res, nullptr, nullptr, &err),
              "retry after mid-synthesis fault failed: " + err);
        CHECK(res.generated_frames == 4u && res.num_samples_per_channel == 4u * 16u &&
                  res.pcm_planar.size() == 2u * res.num_samples_per_channel,
              "recovered synthesis output dimensions mismatch");
    }

    std::printf("[PASS] test_adversarial_fail_closed_and_transactions\n");
    return true;
}

// =============================================================================
// Optional Real-Checkpoint Parity Mode (--tts-gguf / --ref-npz / --check-prompt-npz)
// =============================================================================

bool run_real_checkpoint_parity(const std::string & tts_gguf,
                                const std::string & ref_npz_path,
                                const std::string & prompt_npz_path,
                                int                 n_threads,
                                ggml_type           local_kv_type,
                                bool                teacher_forced,
                                double              min_global_cos,
                                double              min_local_cos) {
    MossTtsRuntime       rt;
    MossTtsRuntimeParams rp{};
    rp.n_threads     = n_threads;
    rp.n_gpu_layers  = 0;
    rp.n_ctx         = 2048;
    rp.n_batch       = 512;
    rp.n_ubatch      = 512;
    rp.local_kv_type = local_kv_type;

    std::string err;
    CHECK(rt.load(tts_gguf, "", "", rp, &err), "load real MOSS-TTS GGUF: " + err);
    std::printf("[real-parity] Loaded TTS GGUF: d=%u n_vq=%u vocab=%d local_kv=%s\n",
                rt.global_hidden_size(), rt.local_config().n_vq, rt.vocab_size(), ggml_type_name(local_kv_type));

    // Optional 100% bit-exact prompt tokenization verification against Python MossTTSLocalProcessor
    if (!prompt_npz_path.empty()) {
        std::map<std::string, NpyArray> pmap;
        CHECK(load_npz(prompt_npz_path, pmap, err), "load --check-prompt-npz: " + err);

        auto check_prompt_case = [&](const std::string & key, const MossTtsPromptRequest & req) -> bool {
            if (!pmap.count(key)) return true;
            const auto &               ref_arr  = pmap.at(key);
            const std::vector<int32_t> ref_ids  = ref_arr.as_i32();
            std::vector<int32_t>       got_ids;
            size_t                     got_toks = 0;
            CHECK(rt.build_prompt_input_ids(req, got_ids, got_toks, &err), "build_prompt " + key + ": " + err);
            const size_t ref_toks = static_cast<size_t>(ref_arr.shape[0]);
            std::printf("[real-parity] Prompt '%s': got_tokens=%zu ref_tokens=%zu\n", key.c_str(), got_toks, ref_toks);
            if (got_ids != ref_ids) {
                const size_t lim = std::min(got_ids.size(), ref_ids.size());
                for (size_t i = 0; i < lim; ++i) {
                    if (got_ids[i] != ref_ids[i]) {
                        std::fprintf(stderr, "  First mismatch at flat idx %zu (row %zu col %zu): got=%d ref=%d\n",
                                     i, i / 13u, i % 13u, got_ids[i], ref_ids[i]);
                        break;
                    }
                }
                return false;
            }
            return true;
        };

        {
            MossTtsPromptRequest r;
            r.mode     = MossTtsPromptMode::GENERATION;
            r.language = "zh";
            r.text     = "你好，世界。[pause 0.5s]欢迎使用端侧语音合成。";
            CHECK(check_prompt_case("prompt_zh_pause", r), "prompt_zh_pause token mismatch");
        }
        {
            MossTtsPromptRequest r;
            r.mode        = MossTtsPromptMode::GENERATION;
            r.language    = "en";
            r.instruction = "calm and natural";
            r.tokens      = 64;
            r.text        = "Hello world [pause 1.0s] voice clone test.";
            if (pmap.count("clone_ref_codes")) {
                r.reference_audio_codes = { pmap.at("clone_ref_codes").as_i32() };
            }
            CHECK(check_prompt_case("prompt_en_clone", r), "prompt_en_clone token mismatch");
        }
        {
            MossTtsPromptRequest r;
            r.mode     = MossTtsPromptMode::CONTINUATION;
            r.language = "en";
            r.text     = "Continue speaking clearly.";
            if (pmap.count("cont_prompt_codes")) {
                r.continuation_audio_codes = pmap.at("cont_prompt_codes").as_i32();
            }
            CHECK(check_prompt_case("prompt_en_cont", r), "prompt_en_cont token mismatch");
        }
        std::printf("[real-parity] All MossTTSLocalProcessor prompt templates 100%% bit-exact!\n");
    }

    if (ref_npz_path.empty()) {
        return true;
    }

    std::map<std::string, NpyArray> ref;
    CHECK(load_npz(ref_npz_path, ref, err), "load --ref-npz: " + err);
    CHECK(ref.count("prompt_input_ids") && ref.count("global_hidden_states") &&
              ref.count("local_text_logits") && ref.count("local_audio_logits"),
          "ref NPZ missing required TTS parity arrays");

    const auto &               prompt_arr = ref.at("prompt_input_ids"); // [T, n_vq+1]
    const size_t               n_prompt   = static_cast<size_t>(prompt_arr.shape[0]);
    const std::vector<int32_t> prompt_ids = prompt_arr.as_i32();

    const auto & ref_hg_arr     = ref.at("global_hidden_states"); // [F, d]
    const size_t num_frames     = static_cast<size_t>(ref_hg_arr.shape[0]);
    const size_t d              = static_cast<size_t>(ref_hg_arr.shape[1]);
    const auto   ref_hg         = ref_hg_arr.as_f32();
    const auto   ref_text_lg    = ref.at("local_text_logits").as_f32();     // [F, 2]
    const auto   ref_audio_lg   = ref.at("local_audio_logits").as_f32();    // [F, n_vq, cb]
    const auto   ref_text_ids   = ref.at("local_text_token_ids").as_i32();  // [F]
    const auto   ref_codes      = ref.at("generated_audio_codes").as_i32(); // [F, n_vq]
    const size_t n_vq           = static_cast<size_t>(ref.at("local_audio_logits").shape[1]);
    const size_t audio_vocab    = static_cast<size_t>(ref.at("local_audio_logits").shape[2]);

    MossTtsSamplingParams sp;
    sp.do_sample        = false;
    sp.max_new_frames   = static_cast<int32_t>(num_frames);
    sp.min_new_frames   = 0;
    sp.decode_audio     = false;
    sp.capture_trace    = true;
    sp.force_all_frames = true;

    MossTtsSynthesisResult res;
    if (!teacher_forced) {
        CHECK(rt.synthesize_from_input_ids(prompt_ids.data(), n_prompt, sp, res, nullptr, nullptr, &err),
              "real parity synthesis failed: " + err);
        CHECK(res.generated_frames == num_frames, "generated frame count mismatch");
    } else {
        // Teacher-forced 13-step parity: feed ref_codes between frames & local steps so 0-ULP BF16 argmax ties
        // cannot mask or cascade across downstream steps. Uses public MossTtsRuntime + MossLocalDepth APIs only.
        MossLocalDepth       local_tf;
        MossLocalDepthParams lp{};
        lp.n_threads = n_threads;
        lp.kv_type   = local_kv_type;
        CHECK(local_tf.load(tts_gguf, lp, &err), "load local_tf: " + err);

        const size_t n_cols = n_vq + 1u;
        const int32_t asst_slot = rt.local_config().audio_assistant_slot_token_id;
        const int32_t aud_end   = rt.local_config().audio_end_token_id;
        std::vector<int32_t> cur_prompt = prompt_ids;

        res.generated_frames = num_frames;
        for (size_t f = 0; f < num_frames; ++f) {
            MossTtsSamplingParams sp1 = sp;
            sp1.max_new_frames        = 1;
            MossTtsSynthesisResult r1;
            CHECK(rt.synthesize_from_input_ids(cur_prompt.data(), cur_prompt.size() / n_cols, sp1, r1, nullptr, nullptr, &err),
                  "teacher-forced global frame failed: " + err);
            if (f == 0) {
                res.global_inputs_embeds = r1.global_inputs_embeds;
            }
            const float * hg_f = r1.global_hidden_states.data();
            res.global_hidden_states.insert(res.global_hidden_states.end(), hg_f, hg_f + d);

            std::vector<float> tl, al, hl;
            CHECK(local_tf.step_initial(hg_f, tl, al, &hl, &err), "teacher-forced step 0: " + err);
            res.local_text_logits.insert(res.local_text_logits.end(), tl.begin(), tl.end());
            res.local_text_token_ids.push_back(tl[0] >= tl[1] ? asst_slot : aud_end);
            res.local_hidden_steps.insert(res.local_hidden_steps.end(), hl.begin(), hl.end());
            res.local_audio_logits.insert(res.local_audio_logits.end(), al.begin(), al.end());
            res.generated_codes.push_back(
                static_cast<int32_t>(std::distance(al.begin(), std::max_element(al.begin(), al.end()))));

            for (size_t ch = 1; ch < n_vq; ++ch) {
                const int32_t ref_prev = ref_codes[f * n_vq + (ch - 1u)];
                CHECK(local_tf.step_channel(static_cast<uint32_t>(ch), ref_prev, al, &hl, &err),
                      "teacher-forced step k: " + err);
                res.local_hidden_steps.insert(res.local_hidden_steps.end(), hl.begin(), hl.end());
                res.local_audio_logits.insert(res.local_audio_logits.end(), al.begin(), al.end());
                res.generated_codes.push_back(
                    static_cast<int32_t>(std::distance(al.begin(), std::max_element(al.begin(), al.end()))));
            }

            // Append ground-truth assistant frame row [asst_slot, ref_codes[f, 0..n_vq-1]] for next Global frame
            cur_prompt.push_back(asst_slot);
            for (size_t ch = 0; ch < n_vq; ++ch) {
                cur_prompt.push_back(ref_codes[f * n_vq + ch]);
            }
        }
    }

    bool all_ok = true;
    if (ref.count("global_inputs_embeds")) {
        const auto    ref_emb = ref.at("global_inputs_embeds").as_f32();
        const Metrics em      = compute_metrics(ref_emb, res.global_inputs_embeds);
        std::printf("[real-parity] global_inputs_embeds: cosine=%.7f max_abs=%.3e\n", em.cosine, em.max_abs_diff);
    }

    double min_hg_cos    = 1.0;
    double min_tl_cos    = 1.0;
    double min_al_cos    = 1.0;
    size_t text_exact    = 0;
    size_t code_exact    = 0;
    size_t code_total    = num_frames * n_vq;

    for (size_t f = 0; f < num_frames; ++f) {
        const Metrics hgm = compute_metrics(ref_hg.data() + f * d, res.global_hidden_states.data() + f * d, d);
        const Metrics tlm = compute_metrics(ref_text_lg.data() + f * 2u, res.local_text_logits.data() + f * 2u, 2u);
        min_hg_cos        = std::min(min_hg_cos, hgm.cosine);
        min_tl_cos        = std::min(min_tl_cos, tlm.cosine);
        if (res.local_text_token_ids[f] == ref_text_ids[f]) {
            ++text_exact;
        }

        double frame_min_al_cos = 1.0;
        size_t frame_code_ok    = 0;
        const bool have_hl_ref  = ref.count("local_hidden_steps") > 0;
        const auto ref_hl       = have_hl_ref ? ref.at("local_hidden_steps").as_f32() : std::vector<float>{};
        for (size_t ch = 0; ch < n_vq; ++ch) {
            const size_t  off = (f * n_vq + ch) * audio_vocab;
            const Metrics am  = compute_metrics(ref_audio_lg.data() + off, res.local_audio_logits.data() + off, audio_vocab);
            frame_min_al_cos  = std::min(frame_min_al_cos, am.cosine);
            min_al_cos        = std::min(min_al_cos, am.cosine);
            if (res.generated_codes[f * n_vq + ch] == ref_codes[f * n_vq + ch]) {
                ++frame_code_ok;
                ++code_exact;
            }
            if (f == 0 || am.cosine < min_local_cos) {
                double hl_cos = -1.0;
                if (have_hl_ref && (f * n_vq + ch + 1u) * d <= res.local_hidden_steps.size()) {
                    hl_cos = compute_metrics(ref_hl.data() + (f * n_vq + ch) * d,
                                             res.local_hidden_steps.data() + (f * n_vq + ch) * d, d).cosine;
                }
                std::printf("    frame=%zu ch=%2zu: h_l_cos=%.7f audio_lg_cos=%.7f max_diff=%.3e (got=%d ref=%d)\n",
                            f, ch, hl_cos, am.cosine, am.max_abs_diff,
                            res.generated_codes[f * n_vq + ch], ref_codes[f * n_vq + ch]);
            }
        }
        std::printf("[real-parity] Frame %zu: h_g_cos=%.7f (max_diff=%.3e) | text_lg_cos=%.7f (got=%d ref=%d) | 12-ch min_audio_lg_cos=%.7f (codes=%zu/%zu)\n",
                    f, hgm.cosine, hgm.max_abs_diff, tlm.cosine, res.local_text_token_ids[f], ref_text_ids[f],
                    frame_min_al_cos, frame_code_ok, n_vq);
    }

    // Overall 13-step logits summary (step 0 binary text + steps 0..11 audio)
    std::printf("[real-parity] SUMMARY: min_h_g_cos=%.7f (gate>=%.4f) | min_text_lg_cos=%.7f | min_audio_lg_cos=%.7f (gate>=%.4f) | text_exact=%zu/%zu | codes_exact=%zu/%zu (%.2f%%)\n",
                min_hg_cos, min_global_cos, min_tl_cos, min_al_cos, min_local_cos,
                text_exact, num_frames, code_exact, code_total,
                100.0 * static_cast<double>(code_exact) / static_cast<double>(std::max<size_t>(1, code_total)));

    if (min_hg_cos < min_global_cos) {
        std::fprintf(stderr, "GATE FAIL: Global hidden state cosine %.7f < %.4f\n", min_hg_cos, min_global_cos);
        all_ok = false;
    }
    if (min_tl_cos < min_local_cos) {
        std::fprintf(stderr, "GATE FAIL: Local binary text logits cosine %.7f < %.4f\n", min_tl_cos, min_local_cos);
        all_ok = false;
    }
    if (min_al_cos < min_local_cos) {
        std::fprintf(stderr, "GATE FAIL: Local audio logits cosine %.7f < %.4f\n", min_al_cos, min_local_cos);
        all_ok = false;
    }
    return all_ok;
}

} // namespace

int main(int argc, char ** argv) {
    std::string tts_gguf;
    std::string ref_npz;
    std::string prompt_npz;
    int         n_threads      = 8;
    ggml_type   local_kv_type  = GGML_TYPE_F16;
    bool        teacher_forced = false;
    double      min_global_cos = 0.999;
    double      min_local_cos  = 0.999;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tts-gguf" && i + 1 < argc) {
            tts_gguf = argv[++i];
        } else if (arg == "--ref-npz" && i + 1 < argc) {
            ref_npz = argv[++i];
        } else if (arg == "--check-prompt-npz" && i + 1 < argc) {
            prompt_npz = argv[++i];
        } else if (arg == "--teacher-forced") {
            teacher_forced = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_positive_int(argv[++i], n_threads)) {
                std::fprintf(stderr, "Invalid --threads\n");
                return 2;
            }
        } else if (arg == "--local-kv" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "f16") {
                local_kv_type = GGML_TYPE_F16;
            } else if (v == "f32") {
                local_kv_type = GGML_TYPE_F32;
            } else {
                std::fprintf(stderr, "Invalid --local-kv (expected f16|f32)\n");
                return 2;
            }
        } else if (arg == "--min-global-cos" && i + 1 < argc) {
            if (!parse_positive_double(argv[++i], min_global_cos)) {
                std::fprintf(stderr, "Invalid --min-global-cos\n");
                return 2;
            }
        } else if (arg == "--min-local-cos" && i + 1 < argc) {
            if (!parse_positive_double(argv[++i], min_local_cos)) {
                std::fprintf(stderr, "Invalid --min-local-cos\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (!tts_gguf.empty()) {
        const bool ok = run_real_checkpoint_parity(tts_gguf, ref_npz, prompt_npz, n_threads, local_kv_type,
                                                   teacher_forced, min_global_cos, min_local_cos);
        return ok ? 0 : 1;
    }

    if (!test_qwen3_skip_lm_head_and_standard_parity()) return 1;
    if (!test_local_depth_13step_and_nano_reuse()) return 1;
    if (!test_templates_sampler_refaudio_and_wav()) return 1;
    if (!test_end_to_end_synthetic_runtime()) return 1;
    if (!test_adversarial_fail_closed_and_transactions()) return 1;

    std::printf("[ALL PASS] test-moss-tts-forward offline L0 suite\n");
    return 0;
}
