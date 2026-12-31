#include "llama-context.h"

#include "ggml.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#endif

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    bool is_counting() const override { return true; }

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_count(size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (in_random_region) {
            throw std::runtime_error("sequential write during active random-write region");
        }
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (in_random_region) {
            throw std::runtime_error("sequential write_tensor during active random-write region");
        }
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    bool can_write_at() const override {
        return true;
    }

    void begin_random_write_region(size_t size) override {
        if (in_random_region) {
            throw std::runtime_error("nested random-write region not supported");
        }
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        region_base_ptr     = ptr;
        region_base_rel_off = size_written;
        region_size         = size;
        in_random_region    = true;
    }

    void write_at(size_t offset, const void * src, size_t size) override {
        if (size == 0) {
            return;
        }
        if (!in_random_region) {
            throw std::runtime_error("write_at outside random-write region");
        }
        if (src == nullptr) {
            throw std::invalid_argument("write_at: null source");
        }
        if (offset < region_base_rel_off) {
            throw std::out_of_range("write_at: offset precedes active region");
        }
        const size_t local = offset - region_base_rel_off;
        if (local > region_size || size > region_size - local) {
            throw std::out_of_range("write_at: write exceeds active region");
        }
        std::memcpy(region_base_ptr + local, src, size);
    }

    void end_random_write_region() override {
        if (!in_random_region) {
            return;
        }
        ptr              += region_size;
        size_written     += region_size;
        buf_size         -= region_size;
        region_base_ptr   = nullptr;
        region_size       = 0;
        in_random_region  = false;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    bool      in_random_region    = false;
    uint8_t * region_base_ptr     = nullptr;
    size_t    region_base_rel_off = 0;
    size_t    region_size         = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : base_ptr(p), total_len(len), ptr(p), buf_size(len) {}

    // The caller flushes on success or before a backing buffer resize.
    // A failed restore can release tensors while unwinding. Discard its
    // remaining queued reads instead of writing to them in the destructor.
    void flush() override {
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
        rinfos.clear();
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // Defer the copy until flush().
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    bool can_read_at() const override {
        return true;
    }

    void skip(size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_ranges_at(const llama_io_read_range * ranges, size_t n_ranges) override {
        for (size_t i = 0; i < n_ranges; ++i) {
            const auto & r = ranges[i];
            if (r.size == 0) {
                continue;
            }
            if (r.dst == nullptr) {
                throw std::invalid_argument("read_ranges_at: null destination");
            }
            if (r.offset > total_len || r.size > total_len - r.offset) {
                throw std::runtime_error("unexpectedly reached end of buffer");
            }
            std::memcpy(r.dst, base_ptr + r.offset, r.size);
        }
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * base_ptr = nullptr;
    size_t total_len = 0;
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

static inline bool tensor_supports_direct_host_io(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->buffer != nullptr &&
           tensor->data != nullptr &&
           ggml_backend_buffer_is_host_addressable(tensor->buffer) &&
           ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static size_t state_io_thread_count(size_t n_slices, size_t total_bytes, int32_t configured_threads) {
    if (n_slices <= 1u || total_bytes < 4u * 1024u * 1024u) {
        return 1u;
    }
    if (configured_threads >= 1) {
        return std::min<size_t>(n_slices, (size_t) std::min<int32_t>(configured_threads, 16));
    }
    const size_t hw = (size_t) std::max(1u, std::thread::hardware_concurrency());
    const size_t cap = (hw >= 6u) ? std::min<size_t>(hw - 2u, 6u) : hw;
    return std::min<size_t>({ n_slices, cap, 6u });
}

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {
#if !defined(_WIN32)
        if (file != nullptr && !file->has_direct_io()) {
            const int fd = file->file_id();
            struct stat st{};
            if (fd >= 0 && ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
                random_write_fd = fd;
            }
        }
#endif
    }

    void write(const void * src, size_t size) override {
        if (in_random_region) {
            throw std::runtime_error("sequential write during active random-write region");
        }
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (in_random_region) {
            throw std::runtime_error("sequential write_tensor during active random-write region");
        }
        if (size == 0) {
            return;
        }
        // Fast zero-copy path for host-addressable non-weight tensors (CPU / Hexagon rpcmem / Metal shared).
        // Callers synchronize backends before state serialization so tensor->data is coherent.
        if (tensor_supports_direct_host_io(tensor)) {
            write((const uint8_t *) tensor->data + offset, size);
            return;
        }
        // Bounded chunk streaming (<= 4 MiB) to avoid large transient heap spikes under mobile memory pressure.
        constexpr size_t kChunkBytes = 4 * 1024 * 1024;
        const size_t buf_cap = std::min(size, kChunkBytes);
        if (temp_buffer.size() < buf_cap) {
            temp_buffer.resize(buf_cap);
        }
        size_t done = 0;
        while (done < size) {
            const size_t cur = std::min(buf_cap, size - done);
            ggml_backend_tensor_get(tensor, temp_buffer.data(), offset + done, cur);
            write(temp_buffer.data(), cur);
            done += cur;
        }
    }

    bool can_write_at() const override {
        return random_write_fd >= 0;
    }

    void begin_random_write_region(size_t size) override {
        if (random_write_fd < 0) {
            throw std::runtime_error("random-access file write not supported");
        }
        if (in_random_region) {
            throw std::runtime_error("nested random-write region not supported");
        }
        if (size > (std::numeric_limits<size_t>::max)() - size_written) {
            throw std::overflow_error("random-write region overflows stream size");
        }
        file->flush();
        const size_t base_file_off = file->tell();
#if !defined(_WIN32)
        const size_t max_off = (size_t) (std::numeric_limits<off_t>::max)();
        if (base_file_off > max_off || size > max_off - base_file_off) {
            throw std::overflow_error("random-write region exceeds off_t");
        }
#endif
        region_base_file_off = base_file_off;
        region_base_rel_off  = size_written;
        region_size          = size;
        in_random_region     = true;
    }

    void write_at(size_t offset, const void * src, size_t size) override {
        if (size == 0) {
            return;
        }
        if (!in_random_region || random_write_fd < 0) {
            throw std::runtime_error("write_at outside active random-write region");
        }
        if (src == nullptr) {
            throw std::invalid_argument("write_at: null source");
        }
        if (offset < region_base_rel_off) {
            throw std::out_of_range("write_at: offset precedes active region");
        }
        const size_t local = offset - region_base_rel_off;
        if (local > region_size || size > region_size - local) {
            throw std::out_of_range("write_at: write exceeds active region");
        }
#if !defined(_WIN32)
        const uint8_t * p = static_cast<const uint8_t *>(src);
        const size_t file_off = region_base_file_off + local;
        size_t done = 0;
        while (done < size) {
            const ssize_t n = ::pwrite(random_write_fd, p + done, size - done, (off_t) (file_off + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(format("write_at pwrite error: %s", std::strerror(errno)));
            }
            if (n == 0) {
                throw std::runtime_error("write_at pwrite made zero progress");
            }
            done += (size_t) n;
        }
#else
        throw std::runtime_error("random-access file write not supported");
#endif
    }

    void end_random_write_region() override {
        if (!in_random_region) {
            return;
        }
        file->seek(region_base_file_off + region_size, SEEK_SET);
        size_written    += region_size;
        region_size      = 0;
        in_random_region = false;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    int    random_write_fd      = -1;
    bool   in_random_region     = false;
    size_t region_base_file_off = 0;
    size_t region_base_rel_off  = 0;
    size_t region_size          = 0;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    explicit llama_io_read_file(llama_file * f, int32_t io_threads = 0) : file(f), configured_io_threads(io_threads) {
        cursor = file->tell();
        if (cursor > file->size()) {
            throw std::runtime_error("state data starts past end of file");
        }
        start_off  = cursor;
        remaining  = file->size() - cursor;
        file_avail = remaining;
        use_pread  = file->pread_supported() && !file->has_direct_io();
        if (use_pread) {
            file->advise_sequential();
        }
    }

    ~llama_io_read_file() override {
        pool.shutdown();
    }

    void read(void * dst, size_t size) override {
        if (size == 0) {
            return;
        }
        // Tensor reads require exact lengths, even when the file backend permits a short read.
        if (size > remaining) {
            throw std::runtime_error("unexpected end of state file");
        }
        if (!use_pread) {
            file->read_raw(dst, size);
            cursor    += size;
            remaining -= size;
            size_read += size;
            return;
        }

        uint8_t * out = reinterpret_cast<uint8_t *>(dst);
        while (size > 0) {
            if (cursor >= meta_off && cursor < meta_off + meta_len) {
                const size_t avail = std::min(size, (meta_off + meta_len) - cursor);
                std::memcpy(out, meta_buf.data() + (cursor - meta_off), avail);
                out       += avail;
                cursor    += avail;
                remaining -= avail;
                size_read += avail;
                size      -= avail;
                continue;
            }
            constexpr size_t kDirectThreshold = 32u * 1024u;
            if (size >= kDirectThreshold) {
                if (!file->pread_raw(out, size, cursor)) {
                    throw std::runtime_error("unexpected end of state file");
                }
                cursor    += size;
                remaining -= size;
                size_read += size;
                size       = 0;
                break;
            }
            const size_t want = std::min(remaining, std::max(size, meta_window));
            meta_buf.resize(want);
            if (!file->pread_raw(meta_buf.data(), want, cursor)) {
                throw std::runtime_error("unexpected end of state file");
            }
            meta_off    = cursor;
            meta_len    = want;
            meta_window = std::min<size_t>(meta_window * 2u, 64u * 1024u);
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size == 0) {
            return;
        }
        if (size > remaining) {
            throw std::runtime_error("unexpected end of state file");
        }
        // Fast zero-copy path for host-addressable non-weight tensors (CPU / Hexagon rpcmem / Metal shared).
        if (tensor_supports_direct_host_io(tensor)) {
            constexpr size_t kMinDeferBytes = 64u * 1024u;
            if (use_pread && size >= kMinDeferBytes) {
                pending_reads.push_back({ cursor, reinterpret_cast<uint8_t *>(tensor->data) + offset, size });
                pending_bytes += size;
                cursor        += size;
                remaining     -= size;
                size_read     += size;
                // Keep inter-tensor metadata probes compact (1 page) instead of reading ahead 64 KiB.
                meta_len       = 0;
                meta_window    = 4096u;
                return;
            }
            read(reinterpret_cast<uint8_t *>(tensor->data) + offset, size);
            return;
        }
        // Bounded chunk streaming (<= 4 MiB) to avoid large transient heap spikes on restore.
        constexpr size_t kChunkBytes = 4 * 1024 * 1024;
        const size_t buf_cap = std::min(size, kChunkBytes);
        if (temp_buffer.size() < buf_cap) {
            temp_buffer.resize(buf_cap);
        }
        size_t done = 0;
        while (done < size) {
            const size_t cur = std::min(buf_cap, size - done);
            read(temp_buffer.data(), cur);
            ggml_backend_tensor_set(tensor, temp_buffer.data(), offset + done, cur);
            done += cur;
        }
    }

    bool can_read_at() const override {
        return use_pread;
    }

    void skip(size_t size) override {
        if (size == 0) {
            return;
        }
        if (size > remaining) {
            throw std::runtime_error("unexpected end of state file");
        }
        if (!use_pread) {
            llama_io_read_i::skip(size);
            return;
        }
        cursor      += size;
        remaining   -= size;
        size_read   += size;
        meta_len     = 0;
        meta_window  = 4096u;
    }

    void read_ranges_at(const llama_io_read_range * ranges, size_t n_ranges) override {
        if (!use_pread) {
            throw std::runtime_error("random-access read_ranges_at not supported");
        }
        if (n_ranges == 0) {
            return;
        }
        constexpr size_t kSliceBytes = 1u * 1024u * 1024u;
        std::vector<pending_read> slices;
        slices.reserve(n_ranges * 4u);
        size_t total_bytes = 0;
        for (size_t i = 0; i < n_ranges; ++i) {
            const auto & r = ranges[i];
            if (r.size == 0) {
                continue;
            }
            if (r.dst == nullptr) {
                throw std::invalid_argument("read_ranges_at: null destination");
            }
            if (r.offset > file_avail || r.size > file_avail - r.offset) {
                throw std::runtime_error("unexpected end of state file");
            }
            const size_t base_file_off = start_off + r.offset;
            uint8_t * dst = static_cast<uint8_t *>(r.dst);
            size_t off = 0;
            while (off < r.size) {
                const size_t cur = std::min(kSliceBytes, r.size - off);
                slices.push_back({ base_file_off + off, dst + off, cur });
                off += cur;
            }
            total_bytes += r.size;
        }
        if (slices.empty()) {
            return;
        }
        const size_t n_threads = state_io_thread_count(slices.size(), total_bytes, configured_io_threads);
        pool.run(file, slices.data(), slices.size(), n_threads);
    }

    void flush() override {
        if (pending_reads.empty()) {
            return;
        }
        constexpr size_t kSliceBytes = 2u * 1024u * 1024u;
        std::vector<pending_read> slices;
        slices.reserve(pending_reads.size() + pending_bytes / kSliceBytes + 1u);
        for (const auto & pr : pending_reads) {
            size_t off = 0;
            while (off < pr.size) {
                const size_t cur = std::min(kSliceBytes, pr.size - off);
                slices.push_back({ pr.file_off + off, pr.dst + off, cur });
                off += cur;
            }
        }
        const size_t total_bytes = pending_bytes;
        const size_t n_threads = state_io_thread_count(slices.size(), total_bytes, configured_io_threads);
        pending_reads.clear();
        pending_bytes = 0;

        pool.run(file, slices.data(), slices.size(), n_threads);
    }

    void finish() {
        flush();
        if (use_pread) {
            file->seek(cursor, SEEK_SET);
        }
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    struct pending_read {
        size_t    file_off;
        uint8_t * dst;
        size_t    size;
    };

    // Scoped reusable worker pool for parallel pread across chunked restore & deferred flush().
    // Lives strictly for the duration of llama_io_read_file (0 idle threads after load finishes).
    struct pread_pool {
        std::mutex               run_mu;
        std::mutex               mu;
        std::condition_variable  cv_work;
        std::condition_variable  cv_done;
        std::vector<std::thread> workers;

        const llama_file   * file       = nullptr;
        const pending_read * slices     = nullptr;
        size_t               n_slices   = 0;
        std::atomic<size_t>  next_idx{ 0 };
        std::atomic<bool>    failed{ false };
        uint64_t             generation = 0;
        size_t               active     = 0;
        bool                 stop       = false;

        ~pread_pool() {
            shutdown();
        }

        void shutdown() noexcept {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                ++generation;
            }
            cv_work.notify_all();
            for (auto & th : workers) {
                if (th.joinable()) {
                    th.join();
                }
            }
            workers.clear();
        }

        void run(const llama_file * f, const pending_read * sl, size_t count, size_t n_threads) {
            if (count == 0) {
                return;
            }
            if (n_threads <= 1u || count <= 1u) {
                for (size_t i = 0; i < count; ++i) {
                    if (!f->pread_raw(sl[i].dst, sl[i].size, sl[i].file_off)) {
                        throw std::runtime_error("parallel pread failed while restoring state tensors");
                    }
                }
                return;
            }

            std::lock_guard<std::mutex> call_lk(run_mu);
            std::unique_lock<std::mutex> lk(mu);
            const size_t want_helpers = n_threads - 1u;
            const uint64_t init_gen = generation;
            while (workers.size() < want_helpers) {
                try {
                    workers.emplace_back([this, init_gen]() { worker_loop(init_gen); });
                } catch (const std::system_error &) {
                    break;
                }
            }
            if (workers.empty()) {
                lk.unlock();
                for (size_t i = 0; i < count; ++i) {
                    if (!f->pread_raw(sl[i].dst, sl[i].size, sl[i].file_off)) {
                        throw std::runtime_error("parallel pread failed while restoring state tensors");
                    }
                }
                return;
            }

            file     = f;
            slices   = sl;
            n_slices = count;
            next_idx.store(0u, std::memory_order_relaxed);
            failed.store(false, std::memory_order_relaxed);
            active   = workers.size();
            ++generation;
            lk.unlock();
            cv_work.notify_all();

            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= count) {
                    break;
                }
                const auto & s = sl[i];
                if (!f->pread_raw(s.dst, s.size, s.file_off)) {
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }

            lk.lock();
            cv_done.wait(lk, [this]() { return active == 0u; });
            const bool had_error = failed.load(std::memory_order_acquire);
            file     = nullptr;
            slices   = nullptr;
            n_slices = 0;
            lk.unlock();

            if (had_error) {
                throw std::runtime_error("parallel pread failed while restoring state tensors");
            }
        }

    private:
        void worker_loop(uint64_t seen_gen) {
            std::unique_lock<std::mutex> lk(mu);
            while (true) {
                cv_work.wait(lk, [this, seen_gen]() { return stop || generation != seen_gen; });
                if (stop) {
                    return;
                }
                seen_gen = generation;
                const llama_file   * f     = file;
                const pending_read * sl    = slices;
                const size_t         count = n_slices;
                lk.unlock();

                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= count) {
                        break;
                    }
                    const auto & s = sl[i];
                    if (!f->pread_raw(s.dst, s.size, s.file_off)) {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                }

                lk.lock();
                if (--active == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    };

    llama_file * file;
    int32_t configured_io_threads = 0;
    size_t start_off   = 0;
    size_t file_avail  = 0;
    size_t cursor      = 0;
    size_t remaining   = 0;
    size_t size_read   = 0;
    bool   use_pread   = false;

    std::vector<uint8_t>      meta_buf;
    size_t                    meta_off    = 0;
    size_t                    meta_len    = 0;
    size_t                    meta_window = 4096u;
    std::vector<pending_read> pending_reads;
    size_t                    pending_bytes = 0;
    std::vector<uint8_t>      temp_buffer;
    pread_pool                pool;
};

// ggml_type_size is the byte size of a whole block for quantized KV.
static int64_t device_view_elements(const ggml_tensor * tensor, size_t bytes) {
    return (int64_t) (bytes / ggml_type_size(tensor->type)) * ggml_blck_size(tensor->type);
}

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = device_view_elements(winfo.tensor, winfo.size);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }

                    // release_buffers() + ensure_buffers() frees and reallocates the backing
                    // buffer while reusing the same ggml_tensor* struct in entry.ctx.
                    // Verify live buffer & data pointers so cached views never UAF freed memory.
                    const auto * src1 = org1->view_src;
                    const void * expected_data = (src1 && src1->data)
                        ? (const void *) ((const char *) src1->data + org1->view_offs)
                        : nullptr;
                    if (org0->buffer != (src1 ? src1->buffer : nullptr) || org0->data != expected_data) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                // Splitting the same payload into more runs can require more alignment padding.
                // A multi-buffer cannot be reused by a single linear allocator.
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size ||
                    mbuf_cur.cpy.empty() || mbuf_cur.cpy.front()->buffer != mbuf_cur.buf.get() ||
                    ggml_backend_buft_get_alloc_size_n(buft, mbuf.cpy.data(), mbuf.n_tensors) >
                        ggml_backend_buffer_get_size(mbuf_cur.buf.get())) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) :
        ptr(p), buf_size(len), mbufs(mbufs) {
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // Physical KV runs can be split or merged during restore. Consume each
        // buffer's saved slices in order, independent of destination boundaries.
        const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
        const auto it = mbufs.find(buft);
        if (it == mbufs.end() || !it->second.buf) {
            throw std::runtime_error("missing device state buffer");
        }
        const auto & saved = it->second.cpy;
        auto & pos = positions[buft];
        while (size > 0) {
            if (pos.index >= saved.size()) {
                throw std::runtime_error("unexpectedly reached end of device state");
            }
            auto * src = saved[pos.index];
            const size_t src_bytes = ggml_nbytes(src);
            const size_t chunk = std::min(size, src_bytes - pos.offset);
            if (src->type != tensor->type || chunk == 0 || chunk % ggml_type_size(src->type) != 0) {
                throw std::runtime_error("incompatible device state slice");
            }
            const int64_t n = device_view_elements(src, chunk);
            // ggml_backend_tensor_copy is synchronous. Only two view descriptors
            // are needed even for a fragmented or transposed cache.
            if (!views) {
                views.reset(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
            }
            ggml_reset(views.get());
            auto * dst = ggml_view_1d(views.get(), tensor, n, offset);
            if (ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to initialize device state destination");
            }
            if (chunk < src_bytes) {
                src = ggml_view_1d(views.get(), src, n, pos.offset);
                if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("failed to initialize device state source");
                }
            }
            ggml_backend_tensor_copy(src, dst);
            pos.offset += chunk;
            if (pos.offset == src_bytes) {
                ++pos.index;
                pos.offset = 0;
            }
            offset += chunk;
            size -= chunk;
        }
    }

    size_t n_bytes() override {
        for (const auto & [buft, pos] : positions) {
            if (pos.index != mbufs.at(buft).cpy.size() || pos.offset != 0) {
                throw std::runtime_error("incomplete device state restore");
            }
        }
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct cursor {
        size_t index = 0;
        size_t offset = 0;
    };
    std::map<ggml_backend_buffer_type_t, cursor> positions;
    ggml_context_ptr views;
    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        const size_t n = state_read_data(io);
        io.flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

static constexpr uint32_t io_magic = LLAMA_STATE_SEQ_MEMORY_MAGIC;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        const size_t n = state_seq_read_data(*io, seq_id, flags);
        io->flush();
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        synchronize();
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io(&file, runtime_cfg.state_io_threads);
        const size_t n_read = state_read_data(io);
        try {
            io.finish();
        } catch (...) {
            if (memory) {
                memory->clear(true);
            }
            throw;
        }

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    synchronize();
    llama_file file(filepath, "wb", /*use_direct_io=*/ false, /*buffer_size=*/ 2u * 1024u * 1024u);

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);
    file.flush();

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out, llama_state_seq_flags flags, bool already_synced) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        if (n_token_count > 0 && tokens_out != nullptr) {
            file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        } else if (n_token_count > 0) {
            file.seek(sizeof(llama_token) * n_token_count, SEEK_CUR);
        }
        if (n_token_count_out != nullptr) {
            *n_token_count_out = n_token_count;
        }
    }

    // restore the context state
    {
        if (!already_synced) {
            sync_backends_no_perf();
        }
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file, runtime_cfg.state_io_threads);
        const size_t nread = state_seq_read_data(io, seq_id, flags);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        try {
            io.finish();
        } catch (...) {
            if (memory) {
                if (seq_id < 0) {
                    memory->clear(true);
                } else {
                    memory->seq_rm(seq_id, -1, -1);
                    bool any_live = memory->get_used_cells_max_p1() != 0;
                    for (llama_seq_id s = 0; !any_live && s < (llama_seq_id) cparams.n_seq_max; ++s) {
                        if (memory->seq_pos_max(s) >= 0) {
                            any_live = true;
                        }
                    }
                    if (!any_live) {
                        memory->clear(true);
                    }
                }
            }
            throw;
        }
        GGML_ASSERT(nread <= state_size);
        const size_t expected_toks = n_token_count_out ? *n_token_count_out : 0;
        if (n_token_count_out != nullptr) {
            GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * expected_toks == file.tell());
        }
    }

    const size_t pos_end = file.tell();
    if (runtime_cfg.state_io_drop_cache && file.size() >= 32u * 1024u * 1024u) {
        file.advise_dontneed();
    }

    return pos_end;
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count, llama_state_seq_flags flags, size_t prealloc_bytes, bool atomic_rename, bool already_synced) {
    const std::string write_path = atomic_rename ? (std::string(filepath) + ".tmp") : std::string(filepath);
    size_t res = 0;

    if (!already_synced) {
        synchronize();
    }

    try {
        {
            llama_file file(write_path.c_str(), "wb", /*use_direct_io=*/ false, /*buffer_size=*/ 2u * 1024u * 1024u);
            if (prealloc_bytes > 0) {
                file.preallocate(prealloc_bytes);
            }

            file.write_u32(LLAMA_STATE_SEQ_MAGIC);
            file.write_u32(LLAMA_STATE_SEQ_VERSION);

            // save the prompt
            file.write_u32((uint32_t) n_token_count);
            if (n_token_count > 0) {
                file.write_raw(tokens, sizeof(llama_token) * n_token_count);
            }

            // save the context state using stream saving
            llama_io_write_file io(&file);
            state_seq_write_data(io, seq_id, flags);
            file.flush();

            res = file.tell();
            GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());
        }

        if (atomic_rename && std::rename(write_path.c_str(), filepath) != 0) {
            std::remove(write_path.c_str());
            throw std::runtime_error(format("failed to atomically rename '%s' to '%s'", write_path.c_str(), filepath));
        }
    } catch (...) {
        std::remove(write_path.c_str());
        throw;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS) != 0 && memory != nullptr) {
        memory->release_buffers();
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
    }

    return res;
}

void llama_context::apply_state_shifts(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // The serialized format stores final positions, not pending RoPE deltas.
    // Size queries must not execute a graph or consume queued operations.
    if (io.is_counting() || !memory->state_needs_shift(seq_id, flags)) {
        return;
    }
    const auto status = memory_update_status(false);
    if (status != LLAMA_MEMORY_STATUS_SUCCESS || !sync_backends_no_perf() || memory->state_needs_shift(seq_id, flags)) {
        throw std::runtime_error("failed to apply pending K-shift before saving state");
    }
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        if (!ensure_kv_resident_from_idle_offload()) {
            throw std::runtime_error("failed to restore idle-offloaded KV state before state_write");
        }
        if (!flush_pending_gdn_commit(/*sync_after=*/ true)) {
            throw std::runtime_error("failed to flush deferred GDN state before state_write");
        }
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        apply_state_shifts(io, -1, LLAMA_STATE_SEQ_FLAGS_NONE);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        if (memory->is_evicted()) {
            if (!memory->ensure_buffers()) {
                throw std::runtime_error("failed to reallocate memory buffers before state_read");
            }
            graph_cache_invalidate();
            last_layout_epoch = current_layout_epoch();
        }
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        if (!ensure_kv_resident_from_idle_offload()) {
            throw std::runtime_error("failed to restore idle-offloaded KV state before state_seq_write");
        }
        if (!flush_pending_gdn_commit(/*sync_after=*/ true)) {
            throw std::runtime_error("failed to flush deferred GDN state before state_seq_write");
        }
        apply_state_shifts(io, seq_id, flags);
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        if (seq_id >= 0) {
            if (!ensure_kv_resident_from_idle_offload()) {
                throw std::runtime_error("failed to restore idle-offloaded KV state before state_seq_read");
            }
        }
        if (memory->is_evicted()) {
            if (!memory->ensure_buffers()) {
                throw std::runtime_error("failed to reallocate memory buffers before state_seq_read");
            }
            graph_cache_invalidate();
            last_layout_epoch = current_layout_epoch();
        }
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

