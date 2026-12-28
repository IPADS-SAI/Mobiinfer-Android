# Shared list of Hexagon host fusion translation units for standalone host tests.
# Sourced by ggml/src/ggml-hexagon/tests/run-*.sh after HEX_DIR is defined.
HTP_FUSION_SRCS=(
    "$HEX_DIR/htp-fusion.cpp"
    "$HEX_DIR/htp-fusion-moe.cpp"
    "$HEX_DIR/htp-fusion-attn.cpp"
    "$HEX_DIR/htp-fusion-qsa.cpp"
    "$HEX_DIR/htp-fusion-gdn.cpp"
)
