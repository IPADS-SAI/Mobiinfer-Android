#!/system/bin/sh
# Run the Android loopback llama-server with App-parity Qwen4-35B-A3B Q2_K + DFlash2
# settings for single-HTP 16 GB devices (chunk paging + shared PF/Dec pool + non-uniform
# chunk geometry + whole-graph DFlash2 batching).
#
# Usage:
#   run-android-qwen4-server.sh BUNDLE_DIR [PORT [DRAFT_GGUF [CTX_SIZE [API_KEY_FILE]]]]
#
# Optional env overrides:
#   ENABLE_MMPROJ=1              Load mmproj eagerly (uses ~900 MiB extra RAM; reduce chunk budget)
#   GGML_HEXAGON_OPPOLL=0|1|2    Override HTP completion polling (default: 1)
#   LLAMA_MOE_CHUNK_PAGING=0|1   Override elastic chunk paging (default: 1)
#   LLAMA_MOE_SHARED_PF_DEC_POOL Override shared prefill/decode pool (default: 1)
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 5 ]; then
    printf 'Usage: %s BUNDLE_DIR [PORT [DRAFT_GGUF [CTX_SIZE [API_KEY_FILE]]]]\n' "$0" >&2
    exit 2
fi

server_dir=$(pwd -P)
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
bundle=$(realpath "$1")
port=${2:-8080}
draft_file=${3:-}
context_size=${4:-4096}
key_file=${5:-}

if [ ! -x "$server_dir/llama-server" ]; then
    printf '%s\n' 'Staged Android llama-server executable not found in current directory.' >&2
    exit 1
fi

export LD_LIBRARY_PATH="$server_dir"
if [ -f "$script_dir/cpu-v86/libggml-cpu.so" ]; then
    export LD_LIBRARY_PATH="$script_dir/cpu-v86:$server_dir"
fi
export ADSP_LIBRARY_PATH="${ADSP_LIBRARY_PATH:-$server_dir}"

# OpenMP & Hexagon HTP hot-path parity with Android App
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GGML_HEXAGON_DEVICES="${GGML_HEXAGON_DEVICES:-1}"
export GGML_HEXAGON_MBUF="${GGML_HEXAGON_MBUF:-256M,512M,4G}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-1}"
export GGML_HEXAGON_MOE_HMX_PIPELINE="${GGML_HEXAGON_MOE_HMX_PIPELINE:-1}"
export GGML_HEXAGON_GRAPH_CACHE_ENTRIES="${GGML_HEXAGON_GRAPH_CACHE_ENTRIES:-256}"
export MTMD_BACKEND_DEVICE="${MTMD_BACKEND_DEVICE:-HTP0}"

# App-parity Qwen4-35B-A3B Q2_K 16 GB single-HTP elastic chunk paging + shared PF/Dec pool
# (phys_avg_W=176: K=4, chunk_slots=52 -> virtual W=208 = 204 cache + 4 prefetch, budget_chunks=135;
#  for peak warm throughput on repeated sessions set DEPTH=0 / DECODE_WINDOW=208 / PREFETCH=0;
#  for cold-domain switching set DEPTH=8 / DECODE_WINDOW=200)
export LLAMA_MOE_HTP_PACKED_DIR="$bundle/experts-htp-tiled"
export LLAMA_MOE_DYNAMIC_WINDOW="${LLAMA_MOE_DYNAMIC_WINDOW:-1}"
export LLAMA_MOE_CHUNK_PAGING="${LLAMA_MOE_CHUNK_PAGING:-1}"
export LLAMA_MOE_SHARED_PF_DEC_POOL="${LLAMA_MOE_SHARED_PF_DEC_POOL:-1}"
export LLAMA_MOE_OWNERSHIP_GROUP="${LLAMA_MOE_OWNERSHIP_GROUP:-1}"
export LLAMA_MOE_CHUNK_PREALLOC="${LLAMA_MOE_CHUNK_PREALLOC:-1}"
export LLAMA_MOE_PF_PROBATION="${LLAMA_MOE_PF_PROBATION:-1}"
export LLAMA_ELASTIC_COMPUTE_UBATCH="${LLAMA_ELASTIC_COMPUTE_UBATCH:-256}"
export LLAMA_MOE_K8_BACKINGS="${LLAMA_MOE_K8_BACKINGS:-4}"
export LLAMA_MOE_CHUNK_SLOTS="${LLAMA_MOE_CHUNK_SLOTS:-52}"
export LLAMA_MOE_CHUNK_BUDGET_CHUNKS="${LLAMA_MOE_CHUNK_BUDGET_CHUNKS:-135}"
export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-204}"
export LLAMA_MOE_LOOKAHEAD_PREFETCH="${LLAMA_MOE_LOOKAHEAD_PREFETCH:-1}"
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH="${LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH:-4}"
export LLAMA_MOE_LOOKAHEAD_HORIZON="${LLAMA_MOE_LOOKAHEAD_HORIZON:-2}"
export LLAMA_MOE_PREFETCH_QUEUE="${LLAMA_MOE_PREFETCH_QUEUE:-4}"
export LLAMA_MOE_PREFETCH_MAX_ROWS="${LLAMA_MOE_PREFETCH_MAX_ROWS:-8}"
export LLAMA_MOE_WINDOW_MAX_ROWS="${LLAMA_MOE_WINDOW_MAX_ROWS:-6}"
export LLAMA_MOE_EXPERT_READY="${LLAMA_MOE_EXPERT_READY:-1}"
export LLAMA_MOE_PREFETCH_REFRESH="${LLAMA_MOE_PREFETCH_REFRESH:-1}"
export LLAMA_MOE_PHASE_REUSE="${LLAMA_MOE_PHASE_REUSE:-0}"
export LLAMA_MOE_PREWARM_PIN="${LLAMA_MOE_PREWARM_PIN:-0}"
export LLAMA_MOE_DSP_SLOT_FASTPATH="${LLAMA_MOE_DSP_SLOT_FASTPATH:-1}"
export LLAMA_MOE_IO_POOL="${LLAMA_MOE_IO_POOL:-1}"
export LLAMA_MOE_IO_THREADS="${LLAMA_MOE_IO_THREADS:-8}"
export LLAMA_MOE_PIN_NON_PRIME="${LLAMA_MOE_PIN_NON_PRIME:-1}"
export LLAMA_MOE_PREFILL_BANKS="${LLAMA_MOE_PREFILL_BANKS:-2}"
export LLAMA_MOE_PREFILL_WARM_ROWS="${LLAMA_MOE_PREFILL_WARM_ROWS:-1024}"
export LLAMA_MOE_PREFILL_WARM_RANK_FIRST="${LLAMA_MOE_PREFILL_WARM_RANK_FIRST:-1}"
export LLAMA_MOE_PREFILL_PREFETCH="${LLAMA_MOE_PREFILL_PREFETCH:-1}"
export LLAMA_MOE_PREFILL_PREFETCH_TOPK="${LLAMA_MOE_PREFILL_PREFETCH_TOPK:-8}"
export LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS="${LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS:-512}"
export LLAMA_MOE_PREFILL_DEC_RAM_HIT="${LLAMA_MOE_PREFILL_DEC_RAM_HIT:-1}"
export LLAMA_MOE_PREFILL_SPLIT="${LLAMA_MOE_PREFILL_SPLIT:-0}"
export LLAMA_MOE_PREFILL_SORT_READS="${LLAMA_MOE_PREFILL_SORT_READS:-1}"
export LLAMA_MOE_CHUNK_EVICT_WEIGHTS="${LLAMA_MOE_CHUNK_EVICT_WEIGHTS:-0:236,1:220,2:232,3:212,4:204,5:180,6:152,7:148,8:148,9:160,10:144,11:148,12:176,13:188,14:204,15:152,16:156,17:176,18:188,19:156,20:136,21:136,22:184,23:152,24:132,25:128,26:160,27:144,28:132,29:140,30:124,31:144,32:136,33:132,34:156,35:144,36:152,37:160,38:168,39:216}"

export LLAMA_Q4_HC_FUSED="${LLAMA_Q4_HC_FUSED:-1}"
export LLAMA_Q4_HC_GROUP_NORM="${LLAMA_Q4_HC_GROUP_NORM:-2}"
export MB_MEDIA_EMBD_BATCH="${MB_MEDIA_EMBD_BATCH:-1}"
export LLAMA_DSPARK_MEDIA_FEATURES="${LLAMA_DSPARK_MEDIA_FEATURES:-1}"
export LLAMA_DSPARK_TARGET_POSITIONS="${LLAMA_DSPARK_TARGET_POSITIONS:-1}"

set --
if [ -n "$key_file" ]; then
    set -- "$@" --api-key-file "$key_file"
fi
if [ "${ENABLE_MMPROJ:-0}" = "1" ] && [ -f "$bundle/models/mmproj-Qwen4-35B-A3B-f16.gguf" ]; then
    set -- "$@" --mmproj "$bundle/models/mmproj-Qwen4-35B-A3B-f16.gguf" \
        --image-min-tokens 1024 --image-max-tokens 1024
fi
if [ -n "$draft_file" ]; then
    export LLAMA_QWEN4_RS="${LLAMA_QWEN4_RS:-5}"
    export LLAMA_Q4_DFLASH_SEL_CPU="${LLAMA_Q4_DFLASH_SEL_CPU:-1}"
    export LLAMA_Q4_DFLASH_SYNC_SCOPE="${LLAMA_Q4_DFLASH_SYNC_SCOPE:-7}"
    export LLAMA_Q4_FUSED_RS_VERIFY="${LLAMA_Q4_FUSED_RS_VERIFY:-2}"
    export LLAMA_Q4_RS_HOST_BUFFER="${LLAMA_Q4_RS_HOST_BUFFER:-1}"
    export LLAMA_Q4_TARGET_SYNC_SCOPE="${LLAMA_Q4_TARGET_SYNC_SCOPE:-3}"
    set -- "$@" --spec-type draft-dflash --spec-draft-model "$draft_file" \
        --spec-draft-device HTP0 --spec-draft-ngl 99 --spec-draft-n-max 5 \
        --spec-draft-threads 4 --spec-draft-threads-batch 4 \
        --spec-draft-poll 0 --spec-draft-poll-batch 0
else
    set -- "$@" --spec-type none
fi

exec "$server_dir/llama-server" \
    --model "$bundle/models/qwen4-les-hexagon.gguf" \
    --alias qwen4-35b-a3b \
    --moe-experts "$LLAMA_MOE_HTP_PACKED_DIR" --moe-slot-bank 256 \
    --host 127.0.0.1 --port "$port" \
    -c "$context_size" -b 1024 -ub 1024 -t 4 -tb 4 --poll 0 --poll-batch 0 \
    --ctx-checkpoints 1 --no-context-shift -np 1 -fit off -ngl 99 --device HTP0 \
    --no-warmup --cache-ram 0 --reasoning off --sleep-idle-seconds 90 -lv 3 "$@"
