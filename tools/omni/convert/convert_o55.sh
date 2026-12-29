#!/usr/bin/env bash
# One-command converter from a HuggingFace MiniCPM-o 5.5 checkpoint directory
# to the llama.cpp / omni deployment bundle layout:
#
#   <out_dir>/
#   ├── model.gguf                          (LLM: F16 or quantized via --quant)
#   ├── vision/
#   │   └── MiniCPM-o-5-vision-F16.gguf
#   ├── audio/
#   │   └── MiniCPM-o-5-audio-F16.gguf
#   ├── tts/
#   │   ├── MiniCPM-o-5-tts-F16.gguf
#   │   └── projector.gguf
#   ├── token2wav-gguf/                     (staged when --token2wav-dir or <hf_dir>/token2wav-gguf exists)
#   └── hexagon-les/                        (optional, when --hexagon-les is set)
#       ├── models/minicpm-o55-les-hexagon.gguf
#       ├── experts-htp-{compact,tiled}/
#       └── experts -> experts-htp-{compact,tiled}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

PYTHON="${PYTHON:-python3}"
BUILD_DIR="${REPO_ROOT}/build"
QUANT=""
KEEP_F16=0
HEXAGON_LES=0
HEXAGON_LIB_DIR=""
COMPACT_Q3K=0
TTS_OUTTYPE="f16"
TOKEN2WAV_DIR=""
SKIP_LLM=0
SKIP_VISION=0
SKIP_AUDIO=0
SKIP_TTS=0

usage() {
    cat <<'EOF'
Usage:
  convert_o55.sh <hf_model_dir> <output_dir> [options]

Options:
  --quant <TYPE>           Quantize LLM GGUF with llama-quantize (e.g. Q4_K_M, Q3_K, Q4_0, Q8_0).
                           When omitted, keeps F16 LLM as <output_dir>/model.gguf.
  --keep-f16               Keep intermediate model-f16.gguf after quantization.
  --hexagon-les            Pack quantized MoE LLM into a Hexagon HTP LES bundle via
                           tools/moe/convert_gguf_hexagon.py (<output_dir>/hexagon-les/).
  --hexagon-lib-dir <DIR>  Directory containing libggml-base.so and libggml-hexagon.so
                           (default: <build_dir>/bin).
  --compact-q3k            Pass --compact-q3k to convert_gguf_hexagon.py
                           (auto-enabled when --quant starts with Q3_K).
  --build-dir <DIR>        CMake build directory containing bin/llama-quantize (default: ./build).
  --tts-outtype <f16|f32>  TTS output precision (default: f16).
  --token2wav-dir <DIR>    Optional directory containing pre-converted token2wav GGUF assets
                           to copy into <output_dir>/token2wav-gguf/.
  --python <BIN>           Python executable (default: python3).
  --skip-llm               Skip LLM conversion (and quantization / Hexagon LES).
  --skip-vision            Skip Vision (mmproj) conversion.
  --skip-audio             Skip Audio (APM) conversion.
  --skip-tts               Skip TTS + projector conversion.
  -h, --help               Show this help message.

Example:
  bash tools/omni/convert/convert_o55.sh ./MiniCPM-o-5_5 ./MiniCPM-o-5_5-gguf --quant Q4_K_M
  bash tools/omni/convert/convert_o55.sh ./MiniCPM-o-5_5 ./MiniCPM-o-5_5-gguf --quant Q3_K --hexagon-les
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quant)
            QUANT="${2:?--quant requires a value}"
            shift 2
            ;;
        --keep-f16)
            KEEP_F16=1
            shift
            ;;
        --hexagon-les)
            HEXAGON_LES=1
            shift
            ;;
        --hexagon-lib-dir)
            HEXAGON_LIB_DIR="${2:?--hexagon-lib-dir requires a path}"
            shift 2
            ;;
        --compact-q3k)
            COMPACT_Q3K=1
            shift
            ;;
        --build-dir)
            BUILD_DIR="${2:?--build-dir requires a path}"
            shift 2
            ;;
        --tts-outtype)
            TTS_OUTTYPE="${2:?--tts-outtype requires f16 or f32}"
            shift 2
            ;;
        --token2wav-dir)
            TOKEN2WAV_DIR="${2:?--token2wav-dir requires a path}"
            shift 2
            ;;
        --python)
            PYTHON="${2:?--python requires a value}"
            shift 2
            ;;
        --skip-llm)
            SKIP_LLM=1
            shift
            ;;
        --skip-vision)
            SKIP_VISION=1
            shift
            ;;
        --skip-audio)
            SKIP_AUDIO=1
            shift
            ;;
        --skip-tts)
            SKIP_TTS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
    echo "error: expected <hf_model_dir> <output_dir>" >&2
    usage >&2
    exit 1
fi

HF_DIR="$(cd "${POSITIONAL[0]}" && pwd)"
OUT_DIR="${POSITIONAL[1]}"

if [[ ! -f "${HF_DIR}/config.json" ]]; then
    echo "error: config.json not found in ${HF_DIR}" >&2
    exit 1
fi

if [[ "${TTS_OUTTYPE}" != "f16" && "${TTS_OUTTYPE}" != "f32" ]]; then
    echo "error: --tts-outtype must be f16 or f32 (got '${TTS_OUTTYPE}')" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}/vision" "${OUT_DIR}/audio" "${OUT_DIR}/tts" "${OUT_DIR}/token2wav-gguf"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

echo "============================================================"
echo "MiniCPM-o 5.5 One-Command GGUF Conversion"
echo "============================================================"
echo "HF model dir : ${HF_DIR}"
echo "Output dir   : ${OUT_DIR}"
echo "Quantization : ${QUANT:-none (F16)}"
echo "Hexagon LES  : ${HEXAGON_LES}"
echo "TTS outtype  : ${TTS_OUTTYPE}"
echo "============================================================"

# 1. LLM backbone (Qwen3.5-MoE)
if [[ ${SKIP_LLM} -eq 0 ]]; then
    if [[ -n "${QUANT}" && "${QUANT^^}" != "NONE" && "${QUANT^^}" != "F16" ]]; then
        LLM_F16="${OUT_DIR}/model-f16.gguf"
        LLM_OUT="${OUT_DIR}/model.gguf"
        QUANTIZE_BIN="${BUILD_DIR}/bin/llama-quantize"
        if [[ ! -x "${QUANTIZE_BIN}" ]]; then
            echo "error: llama-quantize not found at ${QUANTIZE_BIN} (pass --build-dir <dir>)" >&2
            exit 1
        fi
        echo ""
        echo "=== [1/5] Converting LLM backbone (F16) ==="
        "${PYTHON}" "${REPO_ROOT}/convert_hf_to_gguf.py" \
            "${HF_DIR}" \
            --outtype f16 \
            --outfile "${LLM_F16}"

        echo ""
        echo "=== [1b/5] Quantizing LLM backbone (${QUANT}, hexagon_les=${HEXAGON_LES}) ==="
        if [[ ${HEXAGON_LES} -eq 1 && "${QUANT^^}" == Q3_K* ]]; then
            # Keep dense & shared-expert tensors at Q4_K_M while quantizing routed experts to Q3_K
            "${QUANTIZE_BIN}" \
                --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q3_k' \
                "${LLM_F16}" "${LLM_OUT}" Q4_K_M
        elif [[ ${HEXAGON_LES} -eq 1 && "${QUANT^^}" == Q2_K* ]]; then
            # Fast-LES-Q4_0 dense/shexp + Q6_K head + Q2_K routed experts
            "${QUANTIZE_BIN}" \
                --output-tensor-type Q6_K \
                --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q2_k' \
                "${LLM_F16}" "${LLM_OUT}" Q4_0
        else
            "${QUANTIZE_BIN}" "${LLM_F16}" "${LLM_OUT}" "${QUANT}"
        fi
        if [[ ${KEEP_F16} -eq 0 ]]; then
            rm -f "${LLM_F16}"
        fi
    else
        LLM_OUT="${OUT_DIR}/model.gguf"
        echo ""
        echo "=== [1/5] Converting LLM backbone (F16) ==="
        "${PYTHON}" "${REPO_ROOT}/convert_hf_to_gguf.py" \
            "${HF_DIR}" \
            --outtype f16 \
            --outfile "${LLM_OUT}"
    fi

    if [[ ${HEXAGON_LES} -eq 1 ]]; then
        if [[ -z "${HEXAGON_LIB_DIR}" ]]; then
            HEXAGON_LIB_DIR="${BUILD_DIR}/bin"
        fi
        HEX_ARGS=(
            --model "${LLM_OUT}"
            --out-dir "${OUT_DIR}/hexagon-les"
            --out-gguf-name "minicpm-o55-les-hexagon.gguf"
            --lib-dir "${HEXAGON_LIB_DIR}"
            --basename-source
        )
        HEX_EXPERTS_TARGET="experts-htp-tiled"
        if [[ ${COMPACT_Q3K} -eq 1 || "${QUANT^^}" == Q3_K* ]]; then
            HEX_ARGS+=(--compact-q3k)
            HEX_EXPERTS_TARGET="experts-htp-compact"
        fi
        echo ""
        echo "=== [1c/5] Packing Hexagon HTP LES bundle ==="
        "${PYTHON}" "${REPO_ROOT}/tools/moe/convert_gguf_hexagon.py" "${HEX_ARGS[@]}"
        ln -sfn "${HEX_EXPERTS_TARGET}" "${OUT_DIR}/hexagon-les/experts"
    fi
else
    echo ""
    echo "=== [1/5] Skipping LLM (--skip-llm) ==="
fi

# 2. Vision encoder (mmproj)
if [[ ${SKIP_VISION} -eq 0 ]]; then
    echo ""
    echo "=== [2/5] Converting Vision encoder (mmproj F16) ==="
    "${PYTHON}" "${REPO_ROOT}/convert_hf_to_gguf.py" \
        "${HF_DIR}" \
        --mmproj \
        --outtype f16 \
        --outfile "${OUT_DIR}/vision/MiniCPM-o-5-vision-F16.gguf"
else
    echo ""
    echo "=== [2/5] Skipping Vision (--skip-vision) ==="
fi

# 3. Audio encoder (Whisper APM + audio projector)
if [[ ${SKIP_AUDIO} -eq 0 ]]; then
    echo ""
    echo "=== [3/5] Converting Audio encoder (APM F16) ==="
    "${PYTHON}" "${SCRIPT_DIR}/convert_apm.py" \
        "${HF_DIR}" \
        "${OUT_DIR}/audio/MiniCPM-o-5-audio-F16.gguf" \
        --outtype f16
else
    echo ""
    echo "=== [3/5] Skipping Audio (--skip-audio) ==="
fi

# 4. TTS model + semantic projector
if [[ ${SKIP_TTS} -eq 0 ]]; then
    TTS_SUFFIX="F16"
    if [[ "${TTS_OUTTYPE}" == "f32" ]]; then
        TTS_SUFFIX="F32"
    fi
    echo ""
    echo "=== [4/5] Converting TTS (${TTS_SUFFIX}) + Projector (F32) ==="
    "${PYTHON}" "${SCRIPT_DIR}/convert_tts.py" \
        "${HF_DIR}" \
        --outtype "${TTS_OUTTYPE}" \
        --output "${OUT_DIR}/tts/MiniCPM-o-5-tts-${TTS_SUFFIX}.gguf"

    "${PYTHON}" "${SCRIPT_DIR}/convert_projector.py" \
        --model "${HF_DIR}" \
        --output "${OUT_DIR}/tts/projector.gguf"
else
    echo ""
    echo "=== [4/5] Skipping TTS + Projector (--skip-tts) ==="
fi

# 5. Token2Wav assets (stage if available)
echo ""
echo "=== [5/5] Staging Token2Wav assets ==="
SRC_T2W=""
if [[ -n "${TOKEN2WAV_DIR}" ]]; then
    SRC_T2W="${TOKEN2WAV_DIR}"
elif [[ -d "${HF_DIR}/token2wav-gguf" ]]; then
    SRC_T2W="${HF_DIR}/token2wav-gguf"
fi

if [[ -n "${SRC_T2W}" ]]; then
    if [[ ! -d "${SRC_T2W}" ]]; then
        echo "error: --token2wav-dir not found: ${SRC_T2W}" >&2
        exit 1
    fi
    cp -a "${SRC_T2W}/." "${OUT_DIR}/token2wav-gguf/"
    echo "Staged token2wav assets from ${SRC_T2W} -> ${OUT_DIR}/token2wav-gguf/"
else
    echo "Note: no token2wav-gguf directory supplied."
    echo "      Place flow/vocoder GGUFs and prompt cache under:"
    echo "        ${OUT_DIR}/token2wav-gguf/"
fi

echo ""
echo "============================================================"
echo "Conversion complete: ${OUT_DIR}"
echo "============================================================"
find "${OUT_DIR}" -maxdepth 3 \( -type f -o -type l \) | sort
