#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdint>
#include <stdexcept>
#include <string>

// Header marker for host/device state_seq_get_data captures (absent from sequence files).
constexpr uint32_t LLAMA_STATE_SEQ_MEMORY_MAGIC = 0xaf143cd8;

struct ggml_tensor;

struct llama_io_read_range {
    size_t offset = 0; // byte offset relative to stream start (n_bytes() == 0)
    void * dst    = nullptr;
    size_t size   = 0;
};

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    // A size query counts serialized bytes without consuming tensor contents.
    virtual bool is_counting() const { return false; }

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    // Account for `size` payload bytes during a size-counting pass without reading source data.
    virtual void write_count(size_t size) {
        if (is_counting()) {
            write(nullptr, size);
        } else {
            throw std::logic_error("write_count called on non-counting writer");
        }
    }

    // Optional random-access write region support (offsets relative to stream start, n_bytes() == 0).
    // Callers reserve [cur, cur + size) via begin_random_write_region(size), populate every byte
    // via write_at(), and commit the cursor via end_random_write_region().
    virtual bool can_write_at() const { return false; }
    virtual void begin_random_write_region(size_t /*size*/) {
        throw std::runtime_error("random-access write not supported");
    }
    virtual void write_at(size_t /*offset*/, const void * /*src*/, size_t /*size*/) {
        throw std::runtime_error("random-access write not supported");
    }
    virtual void end_random_write_region() {}

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes read so far
    virtual size_t n_bytes() = 0;

    // Complete any deferred tensor reads (e.g., before a memory buffer resize).
    virtual void flush() {}

    // Optional random-access read support for bounded-memory chunked parallel restore.
    virtual bool can_read_at() const { return false; }

    // Advance stream cursor by `size` bytes without consuming payload bytes (validates bounds).
    virtual void skip(size_t size) {
        uint8_t scratch[4096];
        size_t rem = size;
        while (rem > 0) {
            const size_t cur = rem < sizeof(scratch) ? rem : sizeof(scratch);
            read(scratch, cur);
            rem -= cur;
        }
    }

    // Read one or more ranges at offsets relative to stream start (n_bytes() == 0).
    // Does not modify the sequential stream cursor or n_bytes(). Throws on out-of-range or I/O error.
    virtual void read_ranges_at(const llama_io_read_range * /*ranges*/, size_t /*n_ranges*/) {
        throw std::runtime_error("random-access read not supported");
    }

    void read_string(std::string & str);
};
