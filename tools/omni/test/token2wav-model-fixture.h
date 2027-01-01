#pragma once

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

// No downloaded weights. Token2Mel fixes its width (512), encoder depth (6+4),
// and DiT depth (16) in code. Use those dimensions, one-wide FFNs, one ODE
// step, two prompt frames, and a one-channel causal HiFT vocoder.
struct token2wav_model_fixture {
    struct writer {
        ggml_context * ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
        gguf_context * gguf = gguf_init_empty();
        std::vector<std::vector<uint8_t>> storage;

        ~writer() { gguf_free(gguf); ggml_free(ctx); }

        void tensor(const std::string & name, std::initializer_list<int64_t> dims,
                    float value = 0.0f, ggml_type type = GGML_TYPE_F32) {
            auto * t = ggml_new_tensor(ctx, type, int(dims.size()), dims.begin());
            ggml_set_name(t, name.c_str());
            storage.emplace_back(ggml_nbytes(t), 0);
            t->data = storage.back().data();
            if (value != 0.0f) {
                if (type == GGML_TYPE_F32) {
                    std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), value);
                } else {
                    std::fill_n(static_cast<ggml_fp16_t *>(t->data), ggml_nelements(t), ggml_fp32_to_fp16(value));
                }
            }
            gguf_add_tensor(gguf, t);
        }

        void linear(const std::string & name, int64_t in, int64_t out) {
            tensor(name + ".weight", {in, out}, 0, GGML_TYPE_F16);
            tensor(name + ".bias", {out});
        }

        void conv(const std::string & name, int64_t kernel, int64_t in, int64_t out,
                  ggml_type type = GGML_TYPE_F16) {
            tensor(name + ".weight", {kernel, in, out}, 0, type);
            tensor(name + ".bias", {out});
        }

        void norm(const std::string & name, int64_t width) {
            tensor(name + ".weight", {width}, 1);
            tensor(name + ".bias", {width});
        }

        void save(const std::filesystem::path & path) {
            if (!gguf_write_to_file(gguf, path.string().c_str(), false)) {
                throw std::runtime_error("cannot write fixture: " + path.string());
            }
        }
    };

    static void write(const std::filesystem::path & dir) {
        std::filesystem::create_directories(dir);
        {
            writer w;
            for (const char * p : {"embed", "up_embed"}) {
                w.linear(std::string(p) + ".out.0", 512, 512);
                w.norm(std::string(p) + ".out.1", 512);
            }
            w.conv("pre_lookahead_layer.conv1", 4, 512, 512, GGML_TYPE_F32);
            w.conv("pre_lookahead_layer.conv2", 3, 512, 512, GGML_TYPE_F32);
            w.conv("up_layer.conv", 5, 512, 512, GGML_TYPE_F32);
            for (int i = 0; i < 10; ++i) {
                const std::string p = (i < 6 ? "encoders." : "up_encoders.") + std::to_string(i < 6 ? i : i - 6);
                w.norm(p + ".norm_ff", 512);
                w.norm(p + ".norm_mha", 512);
                for (const char * s : {"linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"}) {
                    w.linear(p + ".self_attn." + s, 512, 512);
                }
                w.tensor(p + ".self_attn.pos_bias_u", {64, 8});
                w.tensor(p + ".self_attn.pos_bias_v", {64, 8});
                w.linear(p + ".feed_forward.w_1", 512, 1);
                w.linear(p + ".feed_forward.w_2", 1, 512);
            }
            w.norm("after_norm", 512);
            w.save(dir / "encoder.gguf");
        }
        {
            writer w;
            w.linear("estimator.t_embedder.mlp.0", 256, 1);
            w.linear("estimator.t_embedder.mlp.2", 1, 512);
            w.linear("estimator.in_proj", 320, 512);
            for (int i = 0; i < 16; ++i) {
                const std::string p = "estimator.blocks." + std::to_string(i);
                w.linear(p + ".adaLN_modulation.1", 512, 9 * 512);
                // The DiT linear helper explicitly supports absent weights as
                // identity, including Q/K/V and the FFN. Keep its real attention
                // and convolution graphs, while omitting optional projections.
                w.conv(p + ".conv.block.1", 3, 512, 512);
                w.conv(p + ".conv.block.6", 3, 512, 512);
                w.norm(p + ".conv.block.3", 512);
            }
            w.linear("estimator.final_layer.adaLN_modulation.1", 512, 2 * 512);
            w.linear("estimator.final_layer.linear", 512, 80);
            w.save(dir / "flow.gguf");
        }
        {
            writer w;
            w.tensor("input_embedding.weight", {512, 4219}, 0, GGML_TYPE_F16);
            w.linear("spk_embed_affine_layer", 192, 80);
            w.linear("encoder_proj", 512, 80);
            w.save(dir / "extra.gguf");
        }
        {
            writer w;
            gguf_set_val_bool(w.gguf, "hift.causal", true);
            gguf_set_val_i32(w.gguf, "hift.conv_pre_look_right", 0);
            for (int i = 0; i < 5; ++i) {
                w.conv("f0_predictor.condnet." + std::to_string(2 * i), 1, i == 0 ? 80 : 1, 1, GGML_TYPE_F32);
            }
            w.tensor("f0_predictor.classifier.weight", {1, 1});
            w.tensor("f0_predictor.classifier.bias", {1});
            w.tensor("m_source.l_linear.weight", {9, 1});
            w.tensor("m_source.l_linear.bias", {1});
            w.conv("conv_pre", 1, 80, 1);
            w.conv("conv_post", 1, 1, 18);
            const int up_kernel[] = {16, 10, 6};
            const int down_kernel[] = {30, 6, 1};
            for (int i = 0; i < 3; ++i) {
                w.conv("ups." + std::to_string(i), up_kernel[i], 1, 1);
                w.conv("source_downs." + std::to_string(i), down_kernel[i], 18, 1);
            }
            for (int i = 0; i < 12; ++i) {
                const bool source = i < 3;
                const int kernels[] = {3, 7, 11};
                const int kernel = source ? (i < 2 ? 7 : 11) : kernels[(i - 3) % 3];
                const std::string p = (source ? "source_resblocks." : "resblocks.") + std::to_string(source ? i : i - 3);
                for (int j = 0; j < 3; ++j) {
                    for (int k = 1; k <= 2; ++k) {
                        w.conv(p + ".convs" + std::to_string(k) + "." + std::to_string(j), kernel, 1, 1);
                        w.tensor(p + ".activations" + std::to_string(k) + "." + std::to_string(j) + ".alpha", {1}, 1);
                    }
                }
            }
            w.save(dir / "vocoder.gguf");
        }
        {
            writer w;
            gguf_set_val_i32(w.gguf, "mtmd.prompt_cache.n_timesteps", 1);
            w.tensor("prompt_cache.spk_cb", {192, 1}, 0.01f);
            w.tensor("prompt_cache.conformer_cnn_cache", {512, 6, 1});
            w.tensor("prompt_cache.conformer_att_cache", {128, 2, 8, 10});
            w.tensor("prompt_cache.estimator_cnn_cache", {1024, 2, 16, 2});
            w.tensor("prompt_cache.estimator_att_cache", {128, 2, 128, 2});
            w.save(dir / "prompt.gguf");
        }
    }
};
