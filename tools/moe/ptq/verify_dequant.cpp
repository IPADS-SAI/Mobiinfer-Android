#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>
#include "ggml.h"

static bool parse_i64_strict(const char * s, int64_t & out) {
    if (!s || !*s) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    out = (int64_t) v;
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <ggml_type_int> <n_elem> <in.bin> <out.f32>\n", argv[0]);
        return 1;
    }
    int64_t type_id_raw = -1;
    int64_t n_elem = 0;
    if (!parse_i64_strict(argv[1], type_id_raw) ||
        type_id_raw < 0 ||
        type_id_raw >= (int64_t) GGML_TYPE_COUNT) {
        fprintf(stderr, "Invalid ggml_type_int: %s (expected 0..%d)\n",
                argv[1], (int) GGML_TYPE_COUNT - 1);
        return 1;
    }
    if (!parse_i64_strict(argv[2], n_elem) || n_elem <= 0) {
        fprintf(stderr, "Invalid n_elem: %s\n", argv[2]);
        return 1;
    }
    const int type_id = (int) type_id_raw;
    const auto * traits = ggml_get_type_traits((enum ggml_type) type_id);
    if (!traits || !traits->to_float || traits->blck_size <= 0) {
        fprintf(stderr, "No to_float for type %d\n", type_id);
        return 1;
    }
    if (n_elem % traits->blck_size != 0) {
        fprintf(stderr, "n_elem (%lld) not divisible by block size (%lld)\n",
                (long long) n_elem, (long long) traits->blck_size);
        return 1;
    }
    const size_t n_blocks = (size_t) (n_elem / traits->blck_size);
    if (traits->type_size == 0 || n_blocks > std::numeric_limits<size_t>::max() / traits->type_size) {
        fprintf(stderr, "Byte size overflow for n_elem=%lld\n", (long long) n_elem);
        return 1;
    }
    const size_t in_bytes = n_blocks * traits->type_size;
    std::vector<uint8_t> in_buf(in_bytes);

    FILE * fi = fopen(argv[3], "rb");
    if (!fi) {
        fprintf(stderr, "Cannot open input file: %s\n", argv[3]);
        return 1;
    }
    if (fread(in_buf.data(), 1, in_bytes, fi) != in_bytes) {
        fprintf(stderr, "Short read on %s (expected %zu bytes)\n", argv[3], in_bytes);
        fclose(fi);
        return 1;
    }
    fclose(fi);

    std::vector<float> out_buf((size_t) n_elem);
    traits->to_float(in_buf.data(), out_buf.data(), n_elem);

    FILE * fo = fopen(argv[4], "wb");
    if (!fo) {
        fprintf(stderr, "Cannot open output file: %s\n", argv[4]);
        return 1;
    }
    if (fwrite(out_buf.data(), sizeof(float), out_buf.size(), fo) != out_buf.size()) {
        fprintf(stderr, "Short write on %s\n", argv[4]);
        fclose(fo);
        return 1;
    }
    fclose(fo);
    return 0;
}
