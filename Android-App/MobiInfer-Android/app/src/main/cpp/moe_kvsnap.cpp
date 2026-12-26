#include "moe_kvsnap.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <sstream>
#include <unordered_set>
#include <vector>
#include <unistd.h>

#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/stat.h>
#endif

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#include <arm_neon.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#if defined(__has_include)
#if __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif
#endif
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#endif
#endif

namespace mobiinfer {
namespace {

constexpr int kMetaVersion = 1;

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t sha256_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform_scalar(uint32_t state[8], const uint8_t * blocks, size_t n_blocks) {
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t * block = blocks + blk * 64;
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }
}

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
bool cpu_has_arm64_sha256() {
#if defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO)
    return true;
#elif defined(__linux__) || defined(__ANDROID__)
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
    return supported;
#else
    return false;
#endif
}

__attribute__((target("sha2")))
void sha256_transform_arm64_crypto(uint32_t state[8], const uint8_t * blocks, size_t n_blocks) {
    uint32x4_t s0 = vld1q_u32(state);
    uint32x4_t s1 = vld1q_u32(state + 4);

#define KVSNAP_SHA256_ROUND_SCHED(M0, M1, M2, M3, K_IDX) \
    do { \
        const uint32x4_t wk = vaddq_u32((M0), vld1q_u32(&kSha256K[(K_IDX)])); \
        const uint32x4_t s0_prev = s0; \
        s0 = vsha256hq_u32(s0, s1, wk); \
        s1 = vsha256h2q_u32(s1, s0_prev, wk); \
        (M0) = vsha256su0q_u32((M0), (M1)); \
        (M0) = vsha256su1q_u32((M0), (M2), (M3)); \
    } while (0)

#define KVSNAP_SHA256_ROUND_ONLY(M0, K_IDX) \
    do { \
        const uint32x4_t wk = vaddq_u32((M0), vld1q_u32(&kSha256K[(K_IDX)])); \
        const uint32x4_t s0_prev = s0; \
        s0 = vsha256hq_u32(s0, s1, wk); \
        s1 = vsha256h2q_u32(s1, s0_prev, wk); \
    } while (0)

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t * p = blocks + blk * 64;
        const uint32x4_t s0_save = s0;
        const uint32x4_t s1_save = s1;

        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));

        KVSNAP_SHA256_ROUND_SCHED(m0, m1, m2, m3, 0);
        KVSNAP_SHA256_ROUND_SCHED(m1, m2, m3, m0, 4);
        KVSNAP_SHA256_ROUND_SCHED(m2, m3, m0, m1, 8);
        KVSNAP_SHA256_ROUND_SCHED(m3, m0, m1, m2, 12);

        KVSNAP_SHA256_ROUND_SCHED(m0, m1, m2, m3, 16);
        KVSNAP_SHA256_ROUND_SCHED(m1, m2, m3, m0, 20);
        KVSNAP_SHA256_ROUND_SCHED(m2, m3, m0, m1, 24);
        KVSNAP_SHA256_ROUND_SCHED(m3, m0, m1, m2, 28);

        KVSNAP_SHA256_ROUND_SCHED(m0, m1, m2, m3, 32);
        KVSNAP_SHA256_ROUND_SCHED(m1, m2, m3, m0, 36);
        KVSNAP_SHA256_ROUND_SCHED(m2, m3, m0, m1, 40);
        KVSNAP_SHA256_ROUND_SCHED(m3, m0, m1, m2, 44);

        KVSNAP_SHA256_ROUND_ONLY(m0, 48);
        KVSNAP_SHA256_ROUND_ONLY(m1, 52);
        KVSNAP_SHA256_ROUND_ONLY(m2, 56);
        KVSNAP_SHA256_ROUND_ONLY(m3, 60);

        s0 = vaddq_u32(s0, s0_save);
        s1 = vaddq_u32(s1, s1_save);
    }

#undef KVSNAP_SHA256_ROUND_SCHED
#undef KVSNAP_SHA256_ROUND_ONLY

    vst1q_u32(state, s0);
    vst1q_u32(state + 4, s1);
}
#endif

// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency;
// uses ARMv8 Crypto SHA-256 instructions when available at runtime).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t len) {
        if (!data || len == 0) {
            return;
        }
        const auto * bytes = static_cast<const uint8_t *>(data);
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t need = 64 - buf_len_;
            const size_t take = std::min(need, len);
            std::memcpy(buf_ + buf_len_, bytes, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                transform_blocks(buf_, 1);
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
        const size_t full_blocks = (len - i) / 64;
        if (full_blocks > 0) {
            transform_blocks(bytes + i, full_blocks);
            bit_len_ += static_cast<uint64_t>(full_blocks) * 512u;
            i += full_blocks * 64;
        }
        const size_t rem = len - i;
        if (rem > 0) {
            std::memcpy(buf_ + buf_len_, bytes + i, rem);
            buf_len_ += rem;
        }
    }

    void update_u64_le(uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) {
            le[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
        }
        update(le, sizeof(le));
    }

    void update_field(const std::string & s) {
        update_u64_le(static_cast<uint64_t>(s.size()));
        if (!s.empty()) {
            update(s.data(), s.size());
        }
    }

    std::string final_hex() {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            transform_blocks(buf_, 1);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xffu);
        }
        transform_blocks(buf_, 1);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = state_[i];
            out[i * 8 + 0] = kHex[(w >> 28) & 0xfu];
            out[i * 8 + 1] = kHex[(w >> 24) & 0xfu];
            out[i * 8 + 2] = kHex[(w >> 20) & 0xfu];
            out[i * 8 + 3] = kHex[(w >> 16) & 0xfu];
            out[i * 8 + 4] = kHex[(w >> 12) & 0xfu];
            out[i * 8 + 5] = kHex[(w >> 8) & 0xfu];
            out[i * 8 + 6] = kHex[(w >> 4) & 0xfu];
            out[i * 8 + 7] = kHex[w & 0xfu];
        }
        return out;
    }

private:
    void transform_blocks(const uint8_t * blocks, size_t n_blocks) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
        if (cpu_has_arm64_sha256()) {
            sha256_transform_arm64_crypto(state_, blocks, n_blocks);
            return;
        }
#endif
        sha256_transform_scalar(state_, blocks, n_blocks);
    }

    uint32_t state_[8] = {};
    uint8_t  buf_[64]  = {};
    uint64_t bit_len_  = 0;
    size_t   buf_len_  = 0;
};

bool parse_u64_strict(const std::string & s, uint64_t & out) {
    if (s.empty() || s[0] == '-' || s[0] == '+') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_i64_strict(const std::string & s, int64_t & out) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

bool has_suffix(const std::string & s, const char * suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

} // namespace

std::string kvsnap_sha256_hex(const void * data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

std::string kvsnap_sha256_hex(const std::string & text) {
    return kvsnap_sha256_hex(text.data(), text.size());
}

std::string kvsnap_sha256_file(const std::string & path, uint64_t * out_size) {
#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        return {};
    }
    struct fd_guard {
        int fd;
        ~fd_guard() { ::close(fd); }
    } guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return {};
    }
#if defined(__linux__) || defined(__ANDROID__)
    if (st.st_size > 0) {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
    }
#endif
    constexpr size_t kMinReadBuf = 4096;
    constexpr size_t kMaxReadBuf = 1024 * 1024; // 1 MiB streaming chunks reduce syscalls and keep ARMv8 SHA-256 hot
    size_t buf_size = kMaxReadBuf;
    if (st.st_size >= 0) {
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        if (sz < kMaxReadBuf) {
            buf_size = std::max<size_t>(kMinReadBuf, static_cast<size_t>(sz));
        }
    }
    // The larger buffer is only a throughput optimization. A failed
    // allocation must not invalidate a good snapshot or leak its descriptor.
    std::array<uint8_t, kMinReadBuf> small;
    std::unique_ptr<uint8_t[]> large;
    if (buf_size > small.size()) {
        large.reset(new (std::nothrow) uint8_t[buf_size]);
    }
    uint8_t * const buf = large ? large.get() : small.data();
    const size_t capacity = large ? buf_size : small.size();
    Sha256 h;
    uint64_t total = 0;
    for (;;) {
        const ssize_t got = ::read(fd, buf, capacity);
        if (got > 0) {
            h.update(buf, static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        } else if (got == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            return {};
        }
    }
    if (out_size) {
        *out_size = total;
    }
    return h.final_hex();
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return {};
    }
    Sha256 h;
    std::vector<char> buf(1024 * 1024);
    uint64_t total = 0;
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            h.update(buf.data(), static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        }
    }
    if (ifs.bad()) {
        return {};
    }
    if (out_size) {
        *out_size = total;
    }
    return h.final_hex();
#endif
}

std::string KvSnapFingerprint::compute_key() const {
    Sha256 h;
    h.update_field("kvsnap-v3");
    h.update_field(model_path);
    h.update_u64_le(model_size);
    h.update_u64_le(static_cast<uint64_t>(model_mtime_ns));
    h.update_field(draft_model_path);
    h.update_u64_le(draft_model_size);
    h.update_u64_le(static_cast<uint64_t>(draft_model_mtime_ns));
    h.update_field(speculative_mode);
    h.update_u64_le(static_cast<uint64_t>(static_cast<uint32_t>(n_ctx)));
    h.update_field(kv_type_k);
    h.update_field(kv_type_v);
    h.update_u64_le(kv_paged ? 1u : 0u);
    h.update_u64_le(static_cast<uint64_t>(static_cast<uint32_t>(attn_rot_k)));
    h.update_u64_le(static_cast<uint64_t>(static_cast<uint32_t>(attn_rot_v)));
    h.update_field(system_prompt);
    h.update_field(chat_template_hash);
    return h.final_hex();
}

bool KvSnapStore::is_valid_key(const std::string & key) {
    if (key.size() != 64) {
        return false;
    }
    for (char c : key) {
        const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!is_hex) {
            return false;
        }
    }
    return true;
}

int64_t KvSnapStore::wall_time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

KvSnapStore::KvSnapStore(std::string root_dir, KvSnapConfig config)
    : root_dir_(std::move(root_dir)), config_(config) {
    while (root_dir_.size() > 1 && root_dir_.back() == '/') {
        root_dir_.pop_back();
    }
    if (config_.max_entries == 0) {
        config_.max_entries = 1;
    }
}

std::string KvSnapStore::snap_path_for(const std::string & key) const {
    return root_dir_ + "/" + key + ".kvsnap";
}

std::string KvSnapStore::dft_path_for(const std::string & key) const {
    return root_dir_ + "/" + key + ".kvsnap.dft";
}

std::string KvSnapStore::meta_path_for(const std::string & key) const {
    return root_dir_ + "/" + key + ".meta";
}

bool KvSnapStore::ensure_dir_locked() const {
    if (root_dir_.empty()) {
        return false;
    }
    std::error_code ec;
    if (std::filesystem::is_directory(root_dir_, ec)) {
        return true;
    }
    return std::filesystem::create_directories(root_dir_, ec) ||
           std::filesystem::is_directory(root_dir_, ec);
}

std::string KvSnapStore::make_staging_path(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_valid_key(key) || !ensure_dir_locked()) {
        return {};
    }
    const uint64_t seq = ++tmp_seq_;
    std::ostringstream oss;
    oss << root_dir_ << "/" << key << ".kvsnap.tmp." << static_cast<long>(getpid()) << "." << seq;
    return oss.str();
}

bool KvSnapStore::read_meta_locked(const std::string & meta_path, KvSnapEntry & out) const {
    std::ifstream ifs(meta_path);
    if (!ifs) {
        return false;
    }
    int version = -1;
    KvSnapEntry parsed{};
    std::string line;
    int line_count = 0;
    while (std::getline(ifs, line)) {
        if (++line_count > 32) {
            return false;
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            return false;
        }
        const std::string k = line.substr(0, eq);
        const std::string v = line.substr(eq + 1);
        if (k == "version") {
            uint64_t ver = 0;
            if (!parse_u64_strict(v, ver) || ver > 1000) return false;
            version = static_cast<int>(ver);
        } else if (k == "key") {
            parsed.key = v;
        } else if (k == "size") {
            if (!parse_u64_strict(v, parsed.file_size)) return false;
        } else if (k == "sha256") {
            parsed.file_sha256 = v;
        } else if (k == "dft_size") {
            if (!parse_u64_strict(v, parsed.dft_size)) return false;
        } else if (k == "dft_sha256") {
            parsed.dft_sha256 = v;
        } else if (k == "n_tokens") {
            if (!parse_u64_strict(v, parsed.n_tokens)) return false;
        } else if (k == "last_used_ms") {
            if (!parse_i64_strict(v, parsed.last_used_ms)) return false;
        }
    }
    if (version != kMetaVersion ||
        !is_valid_key(parsed.key) ||
        !is_valid_key(parsed.file_sha256) ||
        parsed.file_size == 0 ||
        parsed.n_tokens == 0) {
        return false;
    }
    if ((parsed.dft_size > 0) != (!parsed.dft_sha256.empty())) {
        return false;
    }
    if (parsed.dft_size > 0 && !is_valid_key(parsed.dft_sha256)) {
        return false;
    }
    parsed.snap_path = snap_path_for(parsed.key);
    out = std::move(parsed);
    return true;
}

bool KvSnapStore::write_meta_atomic_locked(const KvSnapEntry & entry) {
    if (!ensure_dir_locked()) {
        return false;
    }
    const uint64_t seq = ++tmp_seq_;
    std::ostringstream tmp_oss;
    tmp_oss << root_dir_ << "/" << entry.key << ".meta.tmp." << static_cast<long>(getpid()) << "." << seq;
    const std::string tmp_path = tmp_oss.str();
    const std::string dst_path = meta_path_for(entry.key);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return false;
        }
        ofs << "version=" << kMetaVersion << "\n"
            << "key=" << entry.key << "\n"
            << "size=" << entry.file_size << "\n"
            << "sha256=" << entry.file_sha256 << "\n";
        if (entry.dft_size > 0 && !entry.dft_sha256.empty()) {
            ofs << "dft_size=" << entry.dft_size << "\n"
                << "dft_sha256=" << entry.dft_sha256 << "\n";
        }
        ofs << "n_tokens=" << entry.n_tokens << "\n"
            << "last_used_ms=" << entry.last_used_ms << "\n";
        ofs.flush();
        if (!ofs) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }
    if (std::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

void KvSnapStore::remove_pair_locked(const std::string & key) const {
    if (!is_valid_key(key)) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(snap_path_for(key), ec);
    std::filesystem::remove(dft_path_for(key), ec);
    std::filesystem::remove(meta_path_for(key), ec);
}

bool KvSnapStore::commit_staged(const std::string & key,
                                const std::string & staged_path,
                                uint64_t n_tokens,
                                int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string staged_dft = staged_path.empty() ? std::string() : (staged_path + ".dft");
    auto cleanup_staged = [&]() {
        if (!staged_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(staged_path, ec);
            std::filesystem::remove(staged_dft, ec);
        }
    };
    if (!is_valid_key(key) || staged_path.empty() || n_tokens == 0 || !ensure_dir_locked()) {
        cleanup_staged();
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(staged_path, ec)) {
        cleanup_staged();
        return false;
    }
    uint64_t actual_size = 0;
    const std::string digest = kvsnap_sha256_file(staged_path, &actual_size);
    if (digest.empty() || actual_size == 0) {
        cleanup_staged();
        return false;
    }

    uint64_t dft_size = 0;
    std::string dft_digest;
    std::error_code dft_ec;
    const bool has_staged_dft = std::filesystem::is_regular_file(staged_dft, dft_ec);
    if (has_staged_dft) {
        dft_digest = kvsnap_sha256_file(staged_dft, &dft_size);
        if (dft_digest.empty() || dft_size == 0) {
            std::filesystem::remove(staged_dft, dft_ec);
            dft_size = 0;
            dft_digest.clear();
        }
    }

    if (config_.max_total_bytes > 0 && (actual_size + dft_size) > config_.max_total_bytes) {
        // Single snapshot exceeds total quota: skip persistence without evicting existing entries.
        cleanup_staged();
        return false;
    }

    const std::string dst_snap = snap_path_for(key);
    const std::string dst_dft = dft_path_for(key);
    if (std::rename(staged_path.c_str(), dst_snap.c_str()) != 0) {
        cleanup_staged();
        return false;
    }
    if (dft_size > 0) {
        if (std::rename(staged_dft.c_str(), dst_dft.c_str()) != 0) {
            std::filesystem::remove(staged_dft, dft_ec);
            std::filesystem::remove(dst_dft, dft_ec);
            dft_size = 0;
            dft_digest.clear();
        }
    } else {
        std::filesystem::remove(dst_dft, dft_ec);
    }

    KvSnapEntry entry{};
    entry.key = key;
    entry.snap_path = dst_snap;
    entry.file_size = actual_size;
    entry.dft_size = dft_size;
    entry.n_tokens = n_tokens;
    entry.last_used_ms = now_ms > 0 ? now_ms : wall_time_ms();
    entry.file_sha256 = digest;
    entry.dft_sha256 = dft_digest;

    if (!write_meta_atomic_locked(entry)) {
        remove_pair_locked(key);
        return false;
    }

    evict_to_quota_locked(key);
    return true;
}

bool KvSnapStore::lookup_and_validate(const std::string & key,
                                      KvSnapEntry & out_entry,
                                      int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_valid_key(key) || root_dir_.empty()) {
        return false;
    }
    const std::string snap_path = snap_path_for(key);
    const std::string meta_path = meta_path_for(key);

    std::error_code ec_snap;
    std::error_code ec_meta;
    const bool has_snap = std::filesystem::is_regular_file(snap_path, ec_snap);
    const bool has_meta = std::filesystem::is_regular_file(meta_path, ec_meta);
    if (!has_snap && !has_meta) {
        return false;
    }
    if (!has_snap || !has_meta) {
        // Half-written or orphaned entry: clean up silently.
        remove_pair_locked(key);
        return false;
    }

    KvSnapEntry entry{};
    if (!read_meta_locked(meta_path, entry) || entry.key != key) {
        remove_pair_locked(key);
        return false;
    }

    const auto disk_size = std::filesystem::file_size(snap_path, ec_snap);
    if (ec_snap || static_cast<uint64_t>(disk_size) != entry.file_size) {
        remove_pair_locked(key);
        return false;
    }

    uint64_t hashed_size = 0;
    const std::string actual_sha = kvsnap_sha256_file(snap_path, &hashed_size);
    if (actual_sha.empty() || hashed_size != entry.file_size || actual_sha != entry.file_sha256) {
        remove_pair_locked(key);
        return false;
    }

    if (entry.dft_size > 0) {
        const std::string dft_path = dft_path_for(key);
        std::error_code dft_ec;
        if (!std::filesystem::is_regular_file(dft_path, dft_ec)) {
            remove_pair_locked(key);
            return false;
        }
        const auto dft_disk_size = std::filesystem::file_size(dft_path, dft_ec);
        if (dft_ec || static_cast<uint64_t>(dft_disk_size) != entry.dft_size) {
            remove_pair_locked(key);
            return false;
        }
        uint64_t dft_hashed_size = 0;
        const std::string actual_dft_sha = kvsnap_sha256_file(dft_path, &dft_hashed_size);
        if (actual_dft_sha.empty() || dft_hashed_size != entry.dft_size || actual_dft_sha != entry.dft_sha256) {
            remove_pair_locked(key);
            return false;
        }
    }

    // Valid hit: touch LRU timestamp (best effort; hit still succeeds if meta touch fails).
    entry.last_used_ms = now_ms > 0 ? now_ms : wall_time_ms();
    (void) write_meta_atomic_locked(entry);
    out_entry = std::move(entry);
    return true;
}

void KvSnapStore::invalidate(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex_);
    remove_pair_locked(key);
}

void KvSnapStore::sweep_temp_files() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    if (!std::filesystem::is_directory(root_dir_, ec)) {
        return;
    }
    for (const auto & item : std::filesystem::directory_iterator(root_dir_, ec)) {
        if (ec) break;
        const std::string name = item.path().filename().string();
        if (name.find(".tmp") != std::string::npos) {
            std::error_code rm_ec;
            std::filesystem::remove(item.path(), rm_ec);
        }
    }
}

size_t KvSnapStore::clear_all() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    if (!std::filesystem::is_directory(root_dir_, ec)) {
        return 0;
    }
    size_t removed = 0;
    for (const auto & item : std::filesystem::directory_iterator(root_dir_, ec)) {
        if (ec) break;
        std::error_code f_ec;
        if (!item.is_regular_file(f_ec)) {
            continue;
        }
        const std::string name = item.path().filename().string();
        if (has_suffix(name, ".kvsnap") ||
            has_suffix(name, ".kvsnap.dft") ||
            has_suffix(name, ".meta") ||
            name.find(".tmp") != std::string::npos) {
            std::error_code rm_ec;
            if (std::filesystem::remove(item.path(), rm_ec)) {
                ++removed;
            }
        }
    }
    return removed;
}

size_t KvSnapStore::evict_to_quota(const std::string & protect_key) {
    std::lock_guard<std::mutex> lock(mutex_);
    return evict_to_quota_locked(protect_key);
}

size_t KvSnapStore::evict_to_quota_locked(const std::string & protect_key) {
    std::error_code ec;
    if (!std::filesystem::is_directory(root_dir_, ec)) {
        return 0;
    }

    std::unordered_set<std::string> snap_keys;
    std::unordered_set<std::string> meta_keys;

    for (const auto & item : std::filesystem::directory_iterator(root_dir_, ec)) {
        if (ec) break;
        std::error_code f_ec;
        if (!item.is_regular_file(f_ec)) {
            continue;
        }
        const std::string name = item.path().filename().string();
        if (name.find(".tmp") != std::string::npos) {
            continue; // Do not delete in-flight staging files during eviction.
        }
        if (has_suffix(name, ".kvsnap")) {
            const std::string key = name.substr(0, name.size() - 7);
            if (is_valid_key(key)) {
                snap_keys.insert(key);
            } else {
                std::filesystem::remove(item.path(), f_ec);
            }
        } else if (has_suffix(name, ".kvsnap.dft")) {
            const std::string key = name.substr(0, name.size() - 11);
            if (!is_valid_key(key)) {
                std::filesystem::remove(item.path(), f_ec);
            }
        } else if (has_suffix(name, ".meta")) {
            const std::string key = name.substr(0, name.size() - 5);
            if (is_valid_key(key)) {
                meta_keys.insert(key);
            } else {
                std::filesystem::remove(item.path(), f_ec);
            }
        }
    }

    // Remove orphans (kvsnap without meta or meta without kvsnap).
    for (const auto & k : snap_keys) {
        if (meta_keys.find(k) == meta_keys.end()) {
            remove_pair_locked(k);
        }
    }
    for (const auto & k : meta_keys) {
        if (snap_keys.find(k) == snap_keys.end()) {
            remove_pair_locked(k);
        }
    }

    std::vector<KvSnapEntry> entries;
    uint64_t total_bytes = 0;
    for (const auto & k : snap_keys) {
        if (meta_keys.find(k) == meta_keys.end()) {
            continue;
        }
        KvSnapEntry e{};
        std::error_code sz_ec;
        const auto sz = std::filesystem::file_size(snap_path_for(k), sz_ec);
        if (sz_ec || !read_meta_locked(meta_path_for(k), e) || e.key != k ||
            static_cast<uint64_t>(sz) != e.file_size) {
            remove_pair_locked(k);
            continue;
        }
        total_bytes += e.total_size();
        entries.push_back(std::move(e));
    }

    // Remove orphan `.kvsnap.dft` sidecars whose primary key is absent.
    for (const auto & item : std::filesystem::directory_iterator(root_dir_, ec)) {
        if (ec) break;
        std::error_code f_ec;
        if (!item.is_regular_file(f_ec)) continue;
        const std::string name = item.path().filename().string();
        if (has_suffix(name, ".kvsnap.dft")) {
            const std::string key = name.substr(0, name.size() - 11);
            if (snap_keys.find(key) == snap_keys.end() || meta_keys.find(key) == meta_keys.end()) {
                std::filesystem::remove(item.path(), f_ec);
            }
        }
    }

    // Oldest last_used_ms first (deterministic tie-break by key).
    std::sort(entries.begin(), entries.end(), [](const KvSnapEntry & a, const KvSnapEntry & b) {
        if (a.last_used_ms != b.last_used_ms) {
            return a.last_used_ms < b.last_used_ms;
        }
        return a.key < b.key;
    });

    size_t evicted = 0;
    size_t remaining = entries.size();
    for (const auto & e : entries) {
        const bool over_count = remaining > config_.max_entries;
        const bool over_bytes = config_.max_total_bytes > 0 && total_bytes > config_.max_total_bytes;
        if (!over_count && !over_bytes) {
            break;
        }
        if (!protect_key.empty() && e.key == protect_key) {
            continue;
        }
        remove_pair_locked(e.key);
        const uint64_t sz = e.total_size();
        total_bytes = total_bytes >= sz ? (total_bytes - sz) : 0;
        --remaining;
        ++evicted;
    }
    return evicted;
}

KvSnapStats KvSnapStore::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    KvSnapStats out{};
    std::error_code ec;
    if (!std::filesystem::is_directory(root_dir_, ec)) {
        return out;
    }
    for (const auto & item : std::filesystem::directory_iterator(root_dir_, ec)) {
        if (ec) break;
        std::error_code f_ec;
        if (!item.is_regular_file(f_ec)) {
            continue;
        }
        const std::string name = item.path().filename().string();
        if (!has_suffix(name, ".meta")) {
            continue;
        }
        const std::string key = name.substr(0, name.size() - 5);
        if (!is_valid_key(key)) {
            continue;
        }
        KvSnapEntry e{};
        if (!read_meta_locked(item.path().string(), e) || e.key != key) {
            continue;
        }
        const auto sz = std::filesystem::file_size(snap_path_for(key), f_ec);
        if (f_ec || static_cast<uint64_t>(sz) != e.file_size) {
            continue;
        }
        ++out.entry_count;
        out.total_bytes += e.total_size();
    }
    return out;
}

} // namespace mobiinfer
