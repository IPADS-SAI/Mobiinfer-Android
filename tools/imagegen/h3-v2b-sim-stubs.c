// Weak link fallbacks for standalone Hexagon component sims that embed the
// production htp/matmul-ops.c without also compiling htp/unary-ops.c.
// V2b's VAE QKV epilogue (epi_mode 5) is implemented in matmul-ops.c and calls
// the exported rms_norm_f32 row helper defined in unary-ops.c; component sims
// that never exercise the mode-5 epilogue only need the symbols resolved.  The
// full DSP library links the real strong definitions from unary-ops.c, and the
// V2b sims link unary-ops.c directly (never this file).
#include <stdint.h>

__attribute__((weak)) void htp_export_rms_norm_f32_row_init(void * ctx_buf, uint32_t ne0, float epsilon) {
    (void) ctx_buf;
    (void) ne0;
    (void) epsilon;
}

__attribute__((weak)) void htp_export_rms_norm_f32_row_run(void * ctx_buf, const float * src, float * dst, uint32_t num_rows) {
    (void) ctx_buf;
    (void) src;
    (void) dst;
    (void) num_rows;
}
