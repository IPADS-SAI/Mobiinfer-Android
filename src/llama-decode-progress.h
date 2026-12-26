#pragma once

#include "llama.h"

// Internal server interface. The callback runs on the decoding thread after
// each successful microbatch and receives the number of rows processed so far
// in this call. It must not reenter the llama context.
using llama_decode_progress_callback = void (*)(int32_t processed, void * data);

extern "C" LLAMA_API int32_t llama_decode_with_progress(
        llama_context * ctx, llama_batch batch,
        llama_decode_progress_callback callback, void * data);
