#include "android_backend_policy.h"
#include "android_env_guard.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"
#include "ggml-vulkan-probe.h"
#include "ggml.h"
#include "hexagon_arch.h"
#include "jni_device_probe.h"
#include <jni.h>
#include "jni_guard.h"
#include "jni_utf8.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

json error_result(const json & tier0, const char * reason) {
    json result = tier0.is_object() ? tier0 : json::object();
    result["source"] = "PROBED";
    result["status"] = "FAILED";
    result["reason_code"] = reason;
    result["backends"] = json::object();
    return result;
}

bool finite_vector(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

bool run_add_smoke(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params params{ggml_tensor_overhead() * 4 + ggml_graph_overhead() + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_backend_buffer_t buffer = nullptr;
    bool ok = false;
    try {
        ggml_tensor * lhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * out = lhs && rhs ? ggml_add(ctx, lhs, rhs) : nullptr;
        ggml_cgraph * graph = out ? ggml_new_graph(ctx) : nullptr;
        if (!lhs || !rhs || !out || !graph) throw std::runtime_error("add graph allocation");
        if (!ggml_backend_supports_op(backend, out)) throw std::runtime_error("add unsupported");
        ggml_build_forward_expand(graph, out);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("add backend allocation");
        std::vector<float> a(64 * 64), b(64 * 64), expected(a.size()), actual(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = 0.125f + static_cast<float>(i % 17) * 0.01f;
            b[i] = -0.25f + static_cast<float>(i % 11) * 0.02f;
            expected[i] = a[i] + b[i];
        }
        ggml_backend_tensor_set(lhs, a.data(), 0, a.size() * sizeof(float));
        ggml_backend_tensor_set(rhs, b.data(), 0, b.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("add compute");
        ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
        ok = finite_vector(actual);
        for (size_t i = 0; ok && i < actual.size(); ++i) {
            ok = std::fabs(actual[i] - expected[i]) <= 1e-4f;
        }
    } catch (...) {
        ok = false;
    }
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

bool run_rms_norm_smoke(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params params{ggml_tensor_overhead() * 3 + ggml_graph_overhead() + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_backend_buffer_t buffer = nullptr;
    bool ok = false;
    try {
        ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * output = input ? ggml_rms_norm(ctx, input, 1e-6f) : nullptr;
        ggml_cgraph * graph = output ? ggml_new_graph(ctx) : nullptr;
        if (!input || !output || !graph) throw std::runtime_error("rms graph allocation");
        if (!ggml_backend_supports_op(backend, output)) throw std::runtime_error("operation unsupported");
        ggml_build_forward_expand(graph, output);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("rms backend allocation");
        std::vector<float> values(64), actual(64), expected(64);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = -0.75f + static_cast<float>(i % 13) * 0.11f;
            sum_sq += values[i] * values[i];
        }
        const float scale = 1.0f / std::sqrt(sum_sq / values.size() + 1e-6f);
        for (size_t i = 0; i < values.size(); ++i) expected[i] = values[i] * scale;
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("rms compute");
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        ok = finite_vector(actual);
        for (size_t i = 0; ok && i < actual.size(); ++i) {
            ok = std::fabs(actual[i] - expected[i]) <= 2e-4f;
        }
    } catch (...) {
        ok = false;
    }
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

bool run_q4k_mul_mat_vec_smoke(ggml_backend_t backend) {
    if (!backend) return false;
    constexpr int64_t k = 256;
    ggml_init_params params{ggml_tensor_overhead() * 4 + ggml_graph_overhead() + 32768, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_backend_buffer_t buffer = nullptr;
    bool ok = false;
    try {
        ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, 1);
        ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * output = weights && input ? ggml_mul_mat(ctx, weights, input) : nullptr;
        ggml_cgraph * graph = output ? ggml_new_graph(ctx) : nullptr;
        if (!weights || !input || !output || !graph) throw std::runtime_error("q4 graph allocation");
        if (!ggml_backend_supports_op(backend, output)) throw std::runtime_error("operation unsupported");
        ggml_build_forward_expand(graph, output);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("q4 backend allocation");
        std::vector<float> source(k), input_values(k), dequantized(k);
        for (int64_t i = 0; i < k; ++i) {
            source[i] = -1.0f + static_cast<float>(i % 29) * 0.071f;
            input_values[i] = -0.5f + static_cast<float>(i % 19) * 0.053f;
        }
        std::vector<uint8_t> quantized(ggml_row_size(GGML_TYPE_Q4_K, k));
        if (ggml_quantize_chunk(GGML_TYPE_Q4_K, source.data(), quantized.data(), 0, 1, k, nullptr) == 0) {
            throw std::runtime_error("q4 quantization");
        }
        dequantize_row_q4_K(reinterpret_cast<const block_q4_K *>(quantized.data()), dequantized.data(), k);
        float expected = 0.0f;
        for (int64_t i = 0; i < k; ++i) expected += dequantized[i] * input_values[i];
        ggml_backend_tensor_set(weights, quantized.data(), 0, quantized.size());
        ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("q4 compute");
        float actual = 0.0f;
        ggml_backend_tensor_get(output, &actual, 0, sizeof(actual));
        ok = std::isfinite(actual) && std::fabs(actual - expected) <= std::max(0.05f, std::fabs(expected) * 0.02f);
    } catch (...) {
        ok = false;
    }
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

json probe_hexagon(const json & tier0) {
    json result = { {"status", "UNKNOWN"}, {"reason_code", "probe_unavailable"},
                    {"smoke_ops", json::array()}, {"failed_ops", json::array()} };
    int raw_arch = 0;
    bool fastrpc_library_loaded = false;
    (void) mobiinfer::probe_fastrpc_nsp_domains(raw_arch, &fastrpc_library_loaded);
    result["raw_arch"] = raw_arch;
    if (!fastrpc_library_loaded) {
        result["status"] = "NOT_PRESENT";
        result["reason_code"] = "fastrpc_library_missing";
        return result;
    }
    if (raw_arch > 0 && raw_arch < 73) {
        result["status"] = "UNSUPPORTED";
        result["reason_code"] = "raw_arch_below_supported_floor";
        return result;
    }
    const auto shipped = tier0.value("shipped_skels", std::vector<int>{});
    auto compatible = [](int arch, int cap_raw_arch) {
        return arch >= 73 && (cap_raw_arch <= 0 || arch <= cap_raw_arch) &&
               mobiinfer::hexagon_htp_arch_from_version(arch) != mobiinfer::HexagonHtpArch::UNKNOWN;
    };
    if (raw_arch > 0 &&
        std::none_of(shipped.begin(), shipped.end(), [&](int arch) { return compatible(arch, raw_arch); })) {
        result["status"] = "UNSUPPORTED";
        result["reason_code"] = "no_compatible_skel";
        return result;
    }
    // Keep the isolated probe handshake minimal (single HTP0, small MBUF) so
    // OEM DMA-BUF caps never fail a lightweight 64x64 ADD capability smoke.
    if (!mobiinfer::android_env_is_nonempty("GGML_HEXAGON_DEVICES")) {
        mobiinfer::android_set_or_unset_env("GGML_HEXAGON_DEVICES", true, "1");
    }
    if (!mobiinfer::android_env_is_nonempty("GGML_HEXAGON_MBUF")) {
        mobiinfer::android_set_or_unset_env("GGML_HEXAGON_MBUF", true, "64M,128M,256M");
    }
    ggml_backend_dev_t device = ggml_backend_dev_by_name("HTP0");
    if (!device) {
        result["status"] = raw_arch == 0 ? "FAILED" : "NOT_PRESENT";
        result["reason_code"] = raw_arch == 0 ? "arch_probe_failed" : "htp_device_missing";
        return result;
    }
    // Report the actual loaded ISA, including an explicit older supported ISA.
    // If FastRPC DSPRPC_GET_DSP_INFO returned 0 on a vendor ROM but HTP0 loaded
    // a valid shipped skel (>= v73), adopt that verified arch for raw_arch.
    const int selected = mobiinfer::query_hexagon_arch();
    if (raw_arch == 0 && selected >= 73) {
        raw_arch = selected;
        result["raw_arch"] = raw_arch;
    }
    if (raw_arch < 73) {
        result["status"] = "FAILED";
        result["reason_code"] = "arch_probe_failed";
        return result;
    }
    if (!compatible(selected, raw_arch) || std::find(shipped.begin(), shipped.end(), selected) == shipped.end()) {
        result["status"] = "FAILED";
        result["reason_code"] = "skel_mismatch";
        return result;
    }
    ggml_backend_t backend = nullptr;
    try { backend = ggml_backend_dev_init(device, nullptr); } catch (...) { backend = nullptr; }
    if (!backend) {
        result["status"] = "FAILED";
        result["reason_code"] = "session_handshake_failed";
        return result;
    }
    using hwinfo_fn = bool (*)(ggml_backend_t, uint32_t *, uint32_t *, uint64_t *, uint32_t *);
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    const auto hwinfo = reg ? reinterpret_cast<hwinfo_fn>(ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_hexagon_get_hwinfo")) : nullptr;
    uint32_t n_hvx = 0, n_hmx = 0, capabilities = 0;
    uint64_t vtcm = 0;
    const bool handshake = hwinfo && hwinfo(backend, &n_hvx, &n_hmx, &vtcm, &capabilities);
    result["n_hvx"] = n_hvx;
    result["n_hmx"] = n_hmx;
    result["vtcm_bytes"] = vtcm;
    result["capabilities_mask"] = capabilities;
    if (!handshake || n_hvx == 0) {
        result["status"] = "FAILED";
        result["reason_code"] = "hwinfo_handshake_failed";
        ggml_backend_free(backend);
        return result;
    }
    if (run_add_smoke(backend)) {
        result["status"] = "READY";
        result["reason_code"] = "";
        result["smoke_ops"].push_back("ADD_F32_64x64");
        result["selected_skel"] = selected;
    } else {
        result["status"] = "FAILED";
        result["reason_code"] = "ADD_F32_64x64_failed";
        result["failed_ops"].push_back("ADD_F32_64x64");
    }
    ggml_backend_free(backend);
    return result;
}

json probe_vulkan() {
    json result = { {"status", "UNKNOWN"}, {"reason_code", "probe_unavailable"},
                    {"smoke_ops", json::array()}, {"failed_ops", json::array()} };
    ggml_backend_dev_t device = mobiinfer::find_vulkan_gpu_device();
    if (!device) {
        result["status"] = "NOT_PRESENT";
        result["reason_code"] = "vulkan_device_missing";
        return result;
    }
    ggml_backend_t backend = nullptr;
    try { backend = ggml_backend_dev_init(device, nullptr); } catch (...) { backend = nullptr; }
    if (!backend) {
        result["status"] = "FAILED";
        result["reason_code"] = "session_handshake_failed";
        return result;
    }
    using info_fn = bool (*)(ggml_backend_dev_t, ggml_backend_vk_probe_info *);
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    const auto get_info = reg ? reinterpret_cast<info_fn>(ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_vk_get_probe_info")) : nullptr;
    ggml_backend_vk_probe_info info{sizeof(info), 0, 0, 0, 0, 0, 0};
    if (!get_info || !get_info(device, &info) || info.api_version == 0) {
        result["status"] = "FAILED";
        result["reason_code"] = "vulkan_properties_failed";
        ggml_backend_free(backend);
        return result;
    }
    result["api_version"] = info.api_version;
    result["driver_version"] = info.driver_version;
    result["vendor_id"] = info.vendor_id;
    result["device_id"] = info.device_id;
    result["driver_id"] = info.driver_id;
    result["extension_count"] = info.extension_count;
    const bool rms_ok = run_rms_norm_smoke(backend);
    const bool q4_ok = run_q4k_mul_mat_vec_smoke(backend);
    if (rms_ok) result["smoke_ops"].push_back("RMS_NORM_F32_64");
    else result["failed_ops"].push_back("RMS_NORM_F32_64");
    if (q4_ok) result["smoke_ops"].push_back("MUL_MAT_VEC_Q4_K_256");
    else result["failed_ops"].push_back("MUL_MAT_VEC_Q4_K_256");
    result["status"] = (rms_ok && q4_ok) ? "READY" : "FAILED";
    result["reason_code"] = (rms_ok && q4_ok) ? "" : "vulkan_smoke_failed";
    ggml_backend_free(backend);
    return result;
}

json probe(const std::string & tier0_raw, const std::string & backend_name, const char * native_dir) {
    const json tier0 = json::parse(tier0_raw);
    if (!tier0.is_object() || tier0.value("cache_fingerprint", "").empty()) {
        return error_result(tier0, "bad_tier0");
    }
    if (backend_name != "HEXAGON" && backend_name != "VULKAN") {
        return error_result(tier0, "unknown_backend");
    }
    const bool hexagon = backend_name == "HEXAGON";
    const int requested = hexagon ? mobiinfer::kProbeHtp : mobiinfer::kProbeVulkan;
    if (mobiinfer::android_restrict_backends(requested) != requested) {
        return error_result(tier0, "policy_disabled");
    }
    if (hexagon) mobiinfer::android_ensure_adsp_library_path(native_dir);
    const auto started = Clock::now();
    json result = tier0;
    result["source"] = "PROBED";
    result["backends"] = result.value("backends", json::object());
    result["backends"][backend_name] = backend_name == "HEXAGON"
            ? probe_hexagon(tier0) : probe_vulkan();
    const json & hex = result["backends"].value("HEXAGON", json::object());
    const json & vk = result["backends"].value("VULKAN", json::object());
    const std::string hex_status = hex.value("status", "UNKNOWN");
    const std::string vk_status = vk.value("status", "UNKNOWN");
    result["status"] = (hex_status == "READY" || vk_status == "READY") ? "READY" :
                        (hex_status == "PENDING" || vk_status == "PENDING") ? "PENDING" :
                        (hex_status == "NOT_PRESENT" || vk_status == "NOT_PRESENT") ? "NOT_PRESENT" :
                        (hex_status == "UNSUPPORTED" || vk_status == "UNSUPPORTED") ? "UNSUPPORTED" : "FAILED";
    result["probe_duration_ms"] = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - started).count());
    return result;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_probeJson(
        JNIEnv * env, jclass, jstring tier0_json, jstring backend, jstring native_dir) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            jni_guard::ScopedJniUtfChars tier0_chars(env, tier0_json);
            jni_guard::ScopedJniUtfChars backend_chars(env, backend);
            jni_guard::ScopedJniUtfChars library_dir(env, native_dir);
            if (!tier0_chars || !backend_chars || !library_dir) {
                return jni_utf8::new_jstring(env, error_result(json::object(), "null_jni_argument").dump());
            }
            return jni_utf8::new_jstring(env, probe(tier0_chars.str(), backend_chars.str(), library_dir.c_str()).dump());
        },
        [&]() { return jni_utf8::new_jstring(env, error_result(json::object(), "jni_exception").dump()); },
        [](const char *) {});
}
