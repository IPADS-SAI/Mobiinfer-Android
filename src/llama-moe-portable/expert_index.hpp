#pragma once

// Metadata and concurrent, bounded reads for single-file, expert-major GGUFs.
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <filesystem>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace portable_moe {

struct Projection {
    std::string name;                     // full GGUF tensor name
    std::string part;                     // up / gate / gate_up / down / router
    ggml_type type{};
    std::array<int64_t, 4> ne{};          // original GGML dimensions
    size_t row_bytes = 0;
    size_t bytes = 0, elements = 0;       // one expert, or the entire router
    size_t packed_offset = 0;             // byte offset in one cache slot
    uint64_t file_offset = 0;             // absolute byte offset of expert zero

    // Only point a kernel at original GGUF bytes if its effective strides and
    // logical projection still match. A runtime may fuse or repack weights.
    bool matches(const ggml_tensor * t) const {
        if (!t || name != t->name || t->type != type || !std::equal(ne.begin(), ne.end(), t->ne)) {
            return false;
        }
        return t->nb[0] == ggml_type_size(type) && t->nb[1] == row_bytes &&
               t->nb[2] == bytes && t->nb[3] == bytes * size_t(ne[2]);
    }
};

struct ExpertLayer {
    int block = 0;                         // block number from blk.N.*
    size_t index = 0;                      // dense index, independent of N
    size_t experts = 0;
    size_t expert_bytes = 0;                // packed size of one expert
    std::vector<Projection> projections;    // up, gate, down OR gate_up, down
    std::optional<Projection> router;
};

class ExpertIndex {
    struct Close {
        void operator()(FILE * f) const { std::fclose(f); }
    };
    using File = std::unique_ptr<FILE, Close>;
    const std::string path_;
    const File file_;
    const uint64_t size_;
#ifdef _WIN32
    mutable std::mutex seek_mutex_;
#endif
    using Lookup = std::unordered_map<std::string_view, std::pair<size_t, size_t>>;
    Lookup lookup_;

    [[noreturn]] static void fail(const std::string & message) {
        throw std::runtime_error("GGUF expert index: " + message);
    }

    static File open_file(const std::string & path) {
        if (path.empty()) fail("empty path");
#ifdef _WIN32
        const auto native = std::filesystem::u8path(path);
        File f(_wfopen(native.c_str(), L"rb"));
#else
        File f(std::fopen(path.c_str(), "rb"));
#endif
        if (!f) fail("cannot open " + path);
        return f;
    }

    static uint64_t measure(FILE * f) {
#ifdef _WIN32
        if (_fseeki64(f, 0, SEEK_END) != 0) fail("file is not seekable");
        const auto end = _ftelli64(f);
        if (end <= 0 || _fseeki64(f, 0, SEEK_SET) != 0) fail("invalid file length");
        return uint64_t(end);
#else
        struct stat st{};
        if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            fail("expected a regular, nonempty GGUF");
        }
        return uint64_t(st.st_size);
#endif
    }

    bool read_bytes(uint64_t offset, void * dst, size_t n) const {
        if (!dst || offset > size_ || n > size_ - offset) return false;
#ifdef _WIN32
        // Serialize positioning + reading, never share a mutable cursor without
        // the lock. POSIX readers below are independent, including on Android.
        std::lock_guard<std::mutex> guard(seek_mutex_);
        if (_fseeki64(file_.get(), int64_t(offset), SEEK_SET) != 0) return false;
#endif
        auto * p = static_cast<unsigned char *>(dst);
        while (n) {
            const size_t count = (std::min)(n, size_t(1) << 30);
#ifdef _WIN32
            const size_t got = std::fread(p, 1, count, file_.get());
            if (!got) return false;
#else
            const ssize_t got = pread(fileno(file_.get()), p, count, off_t(offset));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            offset += uint64_t(got);
#endif
            n -= size_t(got);
            p += size_t(got);
        }
        return true;
    }

    // Recognize exact GGUF names only. Shared FFNs, biases, scale vectors and
    // alternative packed formats are not interchangeable with expert matrices.
    static const char * parse_name(std::string_view s, int & block) {
        if (s.substr(0, 4) != "blk.") return nullptr;
        s.remove_prefix(4);
        if (s.empty() || s.front() < '0' || s.front() > '9') return nullptr;
        block = 0;
        while (!s.empty() && s.front() >= '0' && s.front() <= '9') {
            int v = s.front() - '0';
            if (block > ((std::numeric_limits<int>::max)() - v) / 10) fail("block number overflow");
            block = block * 10 + v;
            s.remove_prefix(1);
        }
        if (s == ".ffn_up_exps.weight")      return "up";
        if (s == ".ffn_gate_exps.weight")    return "gate";
        if (s == ".ffn_down_exps.weight")    return "down";
        if (s == ".ffn_gate_up_exps.weight") return "gate_up";
        if (s == ".ffn_gate_inp.weight")     return "router";
        return nullptr;
    }

    static Projection describe(const gguf_context * g, int64_t i, const ggml_tensor & t,
                               const char * part, uint64_t offset, size_t size) {
        Projection p;
        p.name = t.name;
        p.part = part;
        p.type = gguf_get_tensor_type(g, i);
        p.file_offset = offset;
        std::copy_n(t.ne, p.ne.size(), p.ne.begin());
        const auto & d = p.ne;
        if (p.type != t.type || d[0] <= 0 || d[1] <= 0 || d[2] <= 0 || d[3] != 1 ||
            (p.part == "router" && d[2] != 1) ||
            uint64_t(d[0]) > SIZE_MAX / uint64_t(d[1]) ||
            uint64_t(d[2]) > SIZE_MAX || size == 0 || size % size_t(d[2]) != 0) {
            fail("unexpected dimensions or size for " + p.name);
        }
        const int64_t block = ggml_blck_size(p.type);
        if (block <= 0 || d[0] % block != 0) fail("unsupported row packing for " + p.name);
        p.elements = size_t(d[0]) * size_t(d[1]);
        p.bytes = size / size_t(d[2]);
        p.row_bytes = ggml_row_size(p.type, d[0]);
        if (p.row_bytes == 0 || p.row_bytes > SIZE_MAX / size_t(d[1]) ||
            p.row_bytes * size_t(d[1]) != p.bytes || !p.matches(&t)) {
            fail("non-contiguous data for " + p.name);
        }
        return p;
    }

    static std::vector<ExpertLayer> parse(FILE * f, uint64_t length, size_t & resident) {
        ggml_context * info = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
            gguf_init_from_file_ptr(f, {true, &info}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(info, ggml_free);
        if (!g || !info) fail("metadata parsing failed");
        const int64_t split = gguf_find_key(g.get(), "split.count");
        if (split >= 0 && (gguf_get_kv_type(g.get(), split) != GGUF_TYPE_UINT16 ||
                           gguf_get_val_u16(g.get(), split) != 1)) {
            fail("sharded files require a separate index");
        }
        const uint64_t base = gguf_get_data_offset(g.get());
        const size_t alignment = gguf_get_alignment(g.get());
        if (base > length || !alignment || base % alignment != 0) fail("invalid data section");

        std::map<int, std::map<std::string, Projection>> blocks;
        // With no_alloc the GGML context holds tensor descriptors only.
        ggml_tensor * tensor = ggml_get_first_tensor(info);
        uint64_t previous_end = base;
        for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); ++i) {
            const char * name = gguf_get_tensor_name(g.get(), i);
            if (!tensor || !name || std::string_view(tensor->name) != name) fail("tensor order mismatch");
            uint64_t rel = gguf_get_tensor_offset(g.get(), i);
            const size_t bytes = gguf_get_tensor_size(g.get(), i);
            if (rel > length - base || bytes > length - base - rel ||
                rel % alignment || base + rel < previous_end) {
                fail(std::string("truncated or overlapping data for ") + name);
            }
            previous_end = base + rel + bytes;
            // The tensor placement overrides keep the PLE table and experts
            // file-backed. All other tensors count against the resident budget.
            int block;
            const char * part = parse_name(name, block);
            if ((!part || std::string_view(part) == "router") &&
                std::string_view(name) != "per_layer_token_embd.weight") {
                if (bytes > SIZE_MAX - resident) fail("resident size overflow");
                resident += bytes;
            }
            if (part) {
                auto p = describe(g.get(), i, *tensor, part, base + rel, bytes);
                if (!blocks[block].emplace(part, std::move(p)).second) fail("duplicate expert projection");
            }
            tensor = ggml_get_next_tensor(info, tensor);
        }
        std::vector<ExpertLayer> result;
        for (auto & block : blocks) {
            auto & fields = block.second;
            if (fields.size() == 1 && fields.count("router")) continue;
            const bool fused = fields.count("gate_up") != 0;
            if (!fields.count("down") || (fused ? fields.count("up") || fields.count("gate")
                                                 : !fields.count("up") || !fields.count("gate"))) {
                fail("incomplete or mixed expert projections at block " + std::to_string(block.first));
            }
            ExpertLayer layer;
            layer.block = block.first;
            layer.index = result.size();
            const auto & up = fields.at(fused ? "gate_up" : "up").ne;
            const auto & down = fields.at("down").ne;
            if ((fused && up[1] % 2 != 0) || up[1] / (fused ? 2 : 1) != down[0] ||
                up[2] != down[2] || (!fused && fields.at("gate").ne != up)) {
                fail("inconsistent expert dimensions at block " + std::to_string(layer.block));
            }
            layer.experts = size_t(up[2]);
            if (fields.count("router")) {
                auto & router = fields.at("router");
                if (router.ne[1] != up[2]) fail("invalid expert count in " + router.name);
                layer.router = std::move(router);
            }
            auto append = [&](const char * part) {
                Projection & p = fields.at(part);
                // Mixed quantization may need stricter alignment than the
                // preceding projection provides. Preserve GGML row strides.
                if (layer.expert_bytes > SIZE_MAX - 63) fail("expert offset overflow");
                p.packed_offset = (layer.expert_bytes + 63) & ~size_t(63);
                if (p.bytes > SIZE_MAX - p.packed_offset) fail("expert size overflow");
                layer.expert_bytes = p.packed_offset + p.bytes;
                layer.projections.push_back(std::move(p));
            };
            if (fused) {
                append("gate_up");
            } else {
                append("up");
                append("gate");
            }
            append("down");
            result.push_back(std::move(layer));
        }
        if (result.empty()) fail("no supported expert layers");
        return result;
    }

    size_t largest(size_t ExpertLayer::* member) const {
        size_t result = 0;
        for (const auto & layer : layers) result = (std::max)(result, layer.*member);
        return result;
    }

public:
    size_t resident_bytes = 0;
    const std::vector<ExpertLayer> layers;
    const size_t max_expert_bytes;
    const size_t max_experts;

    explicit ExpertIndex(const char * path)
        : path_(path ? path : ""), file_(open_file(path_)), size_(measure(file_.get())),
          layers(parse(file_.get(), size_, resident_bytes)), max_expert_bytes(largest(&ExpertLayer::expert_bytes)),
          max_experts(largest(&ExpertLayer::experts)) {
#if !defined(_WIN32) && defined(POSIX_FADV_RANDOM)
        (void) posix_fadvise(fileno(file_.get()), 0, 0, POSIX_FADV_RANDOM);
#endif
        for (const auto & layer : layers) {
            for (size_t i = 0; i < layer.projections.size(); ++i) {
                lookup_.emplace(layer.projections[i].name, std::make_pair(layer.index, i));
            }
        }
    }

    // The strings referenced by lookup_ live in layers. Keep their addresses stable.
    ExpertIndex(const ExpertIndex &) = delete;
    ExpertIndex & operator=(const ExpertIndex &) = delete;
    const std::string & path() const { return path_; }
    uint64_t file_size() const { return size_; }

    bool find(const char * name, size_t & layer, size_t & proj) const {
        if (!name) return false;
        const auto it = lookup_.find(name);
        if (it == lookup_.end()) return false;
        layer = it->second.first;
        proj = it->second.second;
        return true;
    }

    // Offsets and lengths were checked against the entire file at construction.
    // Concurrent readers must each own their output buffer. Discard its contents
    // on false (e.g., a short read after the file was externally truncated).
    bool read_expert(size_t layer, size_t expert, void * dst, size_t capacity) const {
        if (layer >= layers.size() || !dst) return false;
        const auto & l = layers[layer];
        if (expert >= l.experts || capacity < l.expert_bytes) return false;
        for (const auto & p : l.projections) {
            auto * out = static_cast<unsigned char *>(dst) + p.packed_offset;
            if (!read_bytes(p.file_offset + p.bytes * expert, out, p.bytes)) return false;
        }
        return true;
    }

    // The GGUF stores one contiguous region per projection, not a tiled
    // expert directory. Scatter consecutive rows into the final cache slots.
    // On any short read the caller retries every member individually.
    bool read_run(size_t layer, size_t first, uint8_t *const *dst, size_t count) const {
        if (!dst || !count || count > 8 || layer >= layers.size()) return false;
        const auto & l = layers[layer];
        if (first >= l.experts || count > l.experts - first) return false;
#if defined(__linux__)
        iovec parts[8];
        for (const auto & p : l.projections) {
            if (p.bytes > (size_t(1) << 30) / count) return false;
            for (size_t i=0; i<count; ++i) {
                if (!dst[i]) return false;
                parts[i] = {dst[i]+p.packed_offset, p.bytes};
            }
            ssize_t got;
            do {
                got = preadv(fileno(file_.get()), parts, int(count), off_t(p.file_offset + p.bytes*first));
            } while (got < 0 && errno == EINTR);
            if (got < 0 || size_t(got) != p.bytes*count) return false;
        }
#else
        for (size_t i=0; i<count; ++i)
            if (!read_expert(layer, first+i, dst[i], l.expert_bytes)) return false;
#endif
        return true;
    }

    bool read_projection(size_t layer, size_t expert, size_t proj, void * dst, size_t capacity) const {
        if (layer >= layers.size()) return false;
        const auto & l = layers[layer];
        if (expert >= l.experts || proj >= l.projections.size()) return false;
        const auto & p = l.projections[proj];
        return capacity >= p.bytes && read_bytes(p.file_offset + p.bytes * expert, dst, p.bytes);
    }

    bool read_router(size_t layer, void * dst, size_t capacity) const {
        if (layer >= layers.size() || !layers[layer].router) return false;
        const auto & p = *layers[layer].router;
        return capacity >= p.bytes && read_bytes(p.file_offset, dst, p.bytes);
    }
};

} // namespace portable_moe
