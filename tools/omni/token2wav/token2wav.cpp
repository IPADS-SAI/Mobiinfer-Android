#include "t2w-stream-config.h"
#include "gguf.h"
#include "token2wav-profile.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace omni {
namespace flow {

std::vector<std::string> t2w_prompt_cache_candidates(
        const std::string & dir, bool duplex, const std::string & cache_override, const std::string & nt) {
    std::vector<std::string> candidates;
    const auto add = [&](const std::string & path) {
        if (std::find(candidates.begin(), candidates.end(), path) == candidates.end()) {
            candidates.push_back(path);
        }
    };
    const auto add_profile = [&](char steps) {
        add(dir + "/prompt_cache-nt" + steps + ".gguf");
    };
    std::string profile = cache_override.empty() ? nt : cache_override;
    if (profile.size() == 3 && profile.compare(0, 2, "nt") == 0) {
        profile.erase(0, 2);
    }
    const bool is_profile = profile.size() == 1 && std::string("2346").find(profile[0]) != std::string::npos;
    if (is_profile) {
        add_profile(profile[0]);
    }
    if (!cache_override.empty() && !is_profile) {
        add(cache_override);
        add(dir + "/" + cache_override);
    }
    if (t2w_requests_nt2(cache_override, nt) ||
        std::filesystem::path(cache_override).filename() == "prompt_cache-nt2.gguf") {
        add_profile('3');
        add(dir + "/prompt_cache.gguf");
    }
    if (duplex) {
        add_profile('4');
        add_profile('3');
        add_profile('6');
    } else {
        add_profile('6');
        add_profile('4');
        add_profile('3');
    }
    add(dir + "/prompt_cache.gguf");
    add(dir + "/prompt_bundle_en/prompt_cache.gguf");
    return candidates;
}

bool t2w_prompt_cache_is_usable(const std::string & path) {
    namespace fs = std::filesystem;
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return false;
    }
    auto part = fs::symlink_status(path + ".part", error);
    if (fs::exists(part)) {
        return false;
    }
    if (fs::path(path).filename() != "prompt_cache-nt2.gguf") {
        // The prompt loader validates ordinary and explicitly selected voice caches.
        std::ifstream stream(path, std::ios::binary);
        return stream.peek() != std::char_traits<char>::eof();
    }

    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * cache = gguf_init_from_file(path.c_str(), params);
    if (!cache) {
        return false;
    }
    const int64_t key = gguf_find_key(cache, "mtmd.prompt_cache.n_timesteps");
    bool valid = key >= 0 && gguf_get_kv_type(cache, key) == GGUF_TYPE_INT32 &&
                 gguf_get_val_i32(cache, key) == 2;
    const auto file_size = fs::file_size(path, error);
    const size_t data_offset = gguf_get_data_offset(cache);
    valid = valid && !error && data_offset <= file_size;
    for (const char * name : {
             "prompt_cache.spk_cb",
             "prompt_cache.conformer_cnn_cache", "prompt_cache.conformer_att_cache",
             "prompt_cache.estimator_cnn_cache", "prompt_cache.estimator_att_cache",
         }) {
        if (!valid) {
            break;
        }
        const int64_t tensor = gguf_find_tensor(cache, name);
        valid = tensor >= 0 && gguf_get_tensor_type(cache, tensor) == GGML_TYPE_F32;
        if (valid) {
            const size_t offset = gguf_get_tensor_offset(cache, tensor);
            valid = offset <= file_size - data_offset &&
                    gguf_get_tensor_size(cache, tensor) <= file_size - data_offset - offset;
        }
    }
    gguf_free(cache);
    return valid;
}

bool Token2WavSession::init_from_prompt_cache_gguf(const std::string & encoder_gguf,
                                                   const std::string & flow_matching_gguf,
                                                   const std::string & flow_extra_gguf,
                                                   const std::string & prompt_cache_gguf_path,
                                                   const std::string & vocoder_gguf,
                                                   const std::string & device_token2mel,
                                                   const std::string & device_vocoder,
                                                   int                 n_timesteps,
                                                   float               temperature,
                                                   const std::string & coreml_model_path,
                                                   const duplex_cpu::stage & vocoder_budget) {
    std::string selected;
    return init_from_prompt_cache_candidates(
        encoder_gguf, flow_matching_gguf, flow_extra_gguf, {prompt_cache_gguf_path},
        vocoder_gguf, device_token2mel, device_vocoder, n_timesteps, temperature, coreml_model_path, selected, vocoder_budget);
}

bool Token2WavSession::init_from_prompt_cache_candidates(const std::string & encoder_gguf,
                                                         const std::string & flow_matching_gguf,
                                                         const std::string & flow_extra_gguf,
                                                         const std::vector<std::string> & candidates,
                                                         const std::string & vocoder_gguf,
                                                         const std::string & device_token2mel,
                                                         const std::string & device_vocoder,
                                                         int n_timesteps, float temperature,
                                                         const std::string & coreml_model_path,
                                                         std::string & selected,
                                                         const duplex_cpu::stage & vocoder_budget) {
    const auto t0 = std::chrono::steady_clock::now();
    pending_.clear();
    wave_tmp_.clear();
    selected.clear();
    bool models_loaded = false;
    for (const std::string & path : candidates) {
        if (!t2w_prompt_cache_is_usable(path)) {
            continue;
        }
        if (!models_loaded) {
            if (!t2w.load_models(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf,
                                 device_token2mel, device_vocoder, coreml_model_path, vocoder_budget)) {
                return false;
            }
            models_loaded = true;
        }
        if (t2w.start_stream_with_prompt_cache_gguf(path, n_timesteps, temperature)) {
            selected = path;
            break;
        }
    }
    if (selected.empty()) {
        return false;
    }
    const auto   t1     = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    omni::flow::profile::record_init_ms(init_ms);
    if (omni::flow::profile::verbose()) {
        std::fprintf(stderr, "[timing] init_from_prompt_cache_gguf=%.3fms\n", init_ms);
    }

    return true;
}

bool Token2WavSession::init_from_prompt_bundle(const std::string & encoder_gguf,
                                               const std::string & flow_matching_gguf,
                                               const std::string & flow_extra_gguf,
                                               const std::string & prompt_bundle_dir,
                                               const std::string & vocoder_gguf,
                                               const std::string & device_token2mel,
                                               const std::string & device_vocoder,
                                               int                 n_timesteps,
                                               float               temperature,
                                               const std::string & coreml_model_path,
                                               const duplex_cpu::stage & vocoder_budget) {
    // 初始化方式第二种（如要更换示例音频使用此接口作为备用）
    pending_.clear();
    wave_tmp_.clear();
    if (!t2w.load_models(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf, device_token2mel,
                         device_vocoder, coreml_model_path, vocoder_budget)) {
        return false;
    }
    Token2Mel::PromptBundle pb;
    if (!Token2Mel::load_prompt_bundle_dir(prompt_bundle_dir, pb)) {
        return false;
    }
    if (!t2w.start_stream_with_prompt(pb, n_timesteps, temperature)) {
        return false;
    }
    return true;
}

bool Token2WavSession::feed_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out,
                                   std::unique_lock<std::mutex> * vulkan_lock) {
    // 推理送入token第一种（vector返回，持续写到vector中。调用方持有wave_bt_out，返回后数据还在）
    // 在外部做好25token+下一个chunk的3个token，送入28token
    wave_bt_out.clear();
    int64_t T_audio = 0;
    if (!t2w.push_tokens_window(tokens, n_tokens, is_final, wave_bt_out, T_audio, vulkan_lock)) {
        return false;
    }
    return true;
}

bool Token2WavSession::feed_window(const int32_t *              tokens,
                                   int64_t                      n_tokens,
                                   bool                         is_final,
                                   const audio_chunk_callback & on_audio_chunk) {
    // 推理送入token第一种（callback返回，等于调一下就推出来一个chunk，不会有队列存。先把结果写到成员中，再通过回调拿到wave_tmp_.data() ）
    // 在外部做好25token+下一个chunk的3个token，送入28token（example中使用此回调方式，适合边生成边推出）
    wave_tmp_.clear();
    int64_t T_audio = 0;
    if (!t2w.push_tokens_window(tokens, n_tokens, is_final, wave_tmp_, T_audio)) {
        return false;
    }
    if (on_audio_chunk && !wave_tmp_.empty()) {
        const auto t_cb0 = std::chrono::steady_clock::now();
        on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        const auto   t_cb1 = std::chrono::steady_clock::now();
        const double cb_ms = std::chrono::duration<double, std::milli>(t_cb1 - t_cb0).count();
        omni::flow::profile::record_ms("callback", cb_ms);
        if (omni::flow::profile::verbose()) {
            std::fprintf(stderr, "[timing] callback=%.3fms samples=%lld\n",
                         cb_ms, (long long) wave_tmp_.size());
        }
    }
    return true;
}

bool Token2WavSession::feed_tokens(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out) {
    // 推理送入token第二种（vector返回）（不推荐使用）
    // 上层没切好没切好，此处内部自动累积25+3开始推理
    wave_bt_out.clear();
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        std::vector<float>   wave_call;
        int64_t              T_audio = 0;
        if (!t2w.push_tokens_window(window.data(), (int64_t) window.size(), false, wave_call, T_audio)) {
            return false;
        }
        token2wav_utils::append_bt_along_time_b1(wave_call, wave_bt_out);
        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        std::vector<float> wave_call;
        int64_t            T_audio   = 0;
        const int64_t      remaining = (int64_t) pending_.size();
        const int32_t *    tail      = remaining > 0 ? pending_.data() : nullptr;
        if (!t2w.push_tokens_window(tail, remaining, true, wave_call, T_audio)) {
            return false;
        }
        token2wav_utils::append_bt_along_time_b1(wave_call, wave_bt_out);
        pending_.clear();
    }

    return true;
}

bool Token2WavSession::feed_tokens(const int32_t *              tokens,
                                   int64_t                      n_tokens,
                                   bool                         is_final,
                                   const audio_chunk_callback & on_audio_chunk) {
    // 推理送入token第二种（callback返回）（不推荐使用）
    // 上层没切好没切好，此处内部自动累积25+3开始推理
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        int64_t              T_audio = 0;
        wave_tmp_.clear();
        if (!t2w.push_tokens_window(window.data(), (int64_t) window.size(), false, wave_tmp_, T_audio)) {
            return false;
        }
        if (on_audio_chunk && !wave_tmp_.empty()) {
            on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        }
        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        int64_t T_audio = 0;
        wave_tmp_.clear();
        const int64_t   remaining = (int64_t) pending_.size();
        const int32_t * tail      = remaining > 0 ? pending_.data() : nullptr;
        if (!t2w.push_tokens_window(tail, remaining, true, wave_tmp_, T_audio)) {
            return false;
        }
        if (on_audio_chunk && !wave_tmp_.empty()) {
            on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        }
        pending_.clear();
    }

    return true;
}

bool Token2WavSession::reset() {
    // 清空 pending，并将流式缓存恢复到初始 prompt cache（多轮对话无音色漂移）
    pending_.clear();
    wave_tmp_.clear();
    return t2w.reset_stream();
}

}  // namespace flow
}  // namespace omni
