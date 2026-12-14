#!/system/bin/sh
# One foreground-independent, single-turn Mobiinfer CLI request per process.
# Use the MiniCPM-V 4.7 Q3 bundle and the same 80-slot decode window for both builds.
set -eu
runtime=$1
model=$2
tokens=$3
lib=$runtime/lib
experts=$model/experts-htp-tiled
cd "$lib"
export LD_LIBRARY_PATH="/system/lib64:/vendor/lib64:$lib"
export ADSP_LIBRARY_PATH="$lib;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"
export GGML_HEXAGON_DEVICES="${GGML_HEXAGON_DEVICES:-1}"
export GGML_HEXAGON_ARCH="${GGML_HEXAGON_ARCH:-81}"
export GGML_HEXAGON_HOSTBUF="${GGML_HEXAGON_HOSTBUF:-1}"
export GGML_HEXAGON_MBUF="${GGML_HEXAGON_MBUF:-256M,512M,4G}"
export GGML_HEXAGON_OPPOLL=1 GGML_HEXAGON_PROFILE=0
export LLAMA_MOE_HTP_PACKED_DIR="$experts" LLAMA_MOE_DECODE_WINDOW=80 LLAMA_MOE_WINDOW_MAX_ROWS=8
export LLAMA_MOE_IO_POOL=1 LLAMA_MOE_IO_THREADS=8 LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_LOOKAHEAD_HORIZON=2 LLAMA_MOE_PREFETCH_QUEUE=4
export LLAMA_MOE_PREFETCH_MAX_ROWS=8 LLAMA_MOE_PREFETCH_READ=8 LLAMA_MOE_EXPERT_READY=1
export LLAMA_MOE_PREFETCH_REFRESH=1 LLAMA_MOE_PF_PROBATION=0 LLAMA_MOE_EXPERT_IO_BUDGET=0
export LLAMA_MOE_MATMUL_SPLIT=0 LLAMA_MOE_READY_BATCH=1 LLAMA_MOE_READY_GROUP=2

model_gguf="${MOBIINFER_MODEL_GGUF:-minicpm47-les-hexagon.gguf}"
draft_gguf="${MOBIINFER_DRAFT_GGUF:-dspark-MiniCPM-V-4_7-q8_0.gguf}"

exec "$runtime/bin/llama-cli" -m "$model/$model_gguf" \
    --moe-experts "$experts" --moe-slot-bank 256 --device HTP0 -ngl 99 \
    -c 2048 -b 512 -ub 128 -t 8 -tb 8 -fa auto -fit off --no-warmup \
    --seed 42 --temp 0 --single-turn --reasoning off -lv 4 --color off --log-colors off \
    --ignore-eos --spec-type draft-dspark --model-draft "$model/$draft_gguf" \
    --device-draft HTP0 -ngld 99 --spec-draft-n-max 4 --spec-draft-n-min 0 \
    --spec-draft-p-min 0 -n "$tokens" \
    -p 'Write a clean Python class LRUCache with get(key) and put(key, value) in O(1) time using a doubly linked list and dictionary, with complete type hints and docstrings.'
