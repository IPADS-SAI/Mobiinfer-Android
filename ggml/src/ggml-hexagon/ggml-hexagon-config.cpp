#include "ggml-hexagon-config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#if !defined(_MSC_VER)
#include <strings.h>
#endif

namespace {

constexpr size_t kMiB = 1024ul * 1024ul;

const std::pair<const char *, int> kPowerModeNames[] = {
    { "low_power_saver",            HTP_POWER_MODE_LOW_POWER_SAVER },
    { "power_saver",                HTP_POWER_MODE_POWER_SAVER },
    { "high_power_saver",           HTP_POWER_MODE_HIGH_POWER_SAVER },
    { "low_balanced",               HTP_POWER_MODE_LOW_BALANCED },
    { "balanced",                   HTP_POWER_MODE_BALANCED },
    { "high_performance",           HTP_POWER_MODE_HIGH_PERFORMANCE },
    { "sustained_high_performance", HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE },
    { "burst",                      HTP_POWER_MODE_BURST },
    { "default",                    HTP_POWER_MODE_BURST },
};

bool parse_u32_list(const char * str, std::vector<uint32_t> & out) {
    out.clear();
    if (!str || !*str) {
        return false;
    }
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        size_t s = token.find_first_not_of(" \t\r\n");
        size_t e = token.find_last_not_of(" \t\r\n");
        if (s == std::string::npos) {
            return false;
        }
        std::string trimmed = token.substr(s, e - s + 1);
        if (trimmed[0] == '-') {
            return false;
        }
        char * end = nullptr;
        const unsigned long val = std::strtoul(trimmed.c_str(), &end, 0);
        if (end == trimmed.c_str() || !end || *end != '\0') {
            return false;
        }
        out.push_back((uint32_t) val);
    }
    return !out.empty();
}

void parse_devices_spec(
        const char * str_devices,
        std::vector<ggml_hexagon_device_config> & out_devices,
        std::vector<std::string> & warnings) {
    out_devices.clear();

    if (!str_devices || str_devices[0] == '\0') {
        ggml_hexagon_device_config def;
        def.physical_idx = 0;
        def.virtual_idx  = 0;
        def.name         = "HTP0";
        out_devices.push_back(std::move(def));
        return;
    }

    bool is_single_number = true;
    for (int i = 0; str_devices[i] != '\0'; i++) {
        if (!std::isdigit((unsigned char) str_devices[i])) {
            is_single_number = false;
            break;
        }
    }

    if (is_single_number) {
        int n = std::atoi(str_devices);
        if (n < 1) n = 1;
        if (n > GGML_HEXAGON_MAX_SESSIONS) n = GGML_HEXAGON_MAX_SESSIONS;
        out_devices.reserve((size_t) n);
        for (int i = 0; i < n; i++) {
            ggml_hexagon_device_config d;
            d.physical_idx = 0;
            d.virtual_idx  = i;
            d.name         = "HTP" + std::to_string(i);
            out_devices.push_back(std::move(d));
        }
        return;
    }

    std::string s_devices(str_devices);
    std::vector<std::string> items;
    std::string curr_item;
    int bracket_depth = 0;
    for (char ch : s_devices) {
        if (ch == '[') {
            bracket_depth++;
            curr_item += ch;
        } else if (ch == ']') {
            if (bracket_depth > 0) bracket_depth--;
            curr_item += ch;
        } else if (ch == ',' && bracket_depth == 0) {
            size_t s = curr_item.find_first_not_of(" \t\r\n");
            size_t e = curr_item.find_last_not_of(" \t\r\n");
            if (s != std::string::npos) {
                items.push_back(curr_item.substr(s, e - s + 1));
            }
            curr_item.clear();
        } else {
            curr_item += ch;
        }
    }
    {
        size_t s = curr_item.find_first_not_of(" \t\r\n");
        size_t e = curr_item.find_last_not_of(" \t\r\n");
        if (s != std::string::npos) {
            items.push_back(curr_item.substr(s, e - s + 1));
        }
    }

    for (const auto & item : items) {
        size_t b_open  = item.find('[');
        size_t b_close = item.rfind(']');

        if (b_open != std::string::npos && b_close != std::string::npos && b_close > b_open) {
            std::string dev_name = item.substr(0, b_open);
            std::string content  = item.substr(b_open + 1, b_close - b_open - 1);

            int virt = 0;
            std::string phys_spec = content;
            size_t colon_pos = content.find(':');
            if (colon_pos != std::string::npos) {
                phys_spec = content.substr(0, colon_pos);
                try {
                    virt = std::stoi(content.substr(colon_pos + 1));
                } catch (...) {
                    virt = 0;
                }
            } else {
                size_t dev_colon = dev_name.find(':');
                if (dev_colon != std::string::npos) {
                    try {
                        virt = std::stoi(dev_name.substr(dev_colon + 1));
                    } catch (...) {
                        virt = 0;
                    }
                }
            }

            std::vector<int> phys_list;
            std::stringstream pss(phys_spec);
            std::string p_part;
            while (std::getline(pss, p_part, ',')) {
                size_t ps = p_part.find_first_not_of(" \t\r\n");
                size_t pe = p_part.find_last_not_of(" \t\r\n");
                if (ps == std::string::npos) continue;
                p_part = p_part.substr(ps, pe - ps + 1);

                size_t dash_pos = p_part.find('-');
                if (dash_pos != std::string::npos) {
                    try {
                        int p_start = std::stoi(p_part.substr(0, dash_pos));
                        int p_end   = std::stoi(p_part.substr(dash_pos + 1));
                        for (int p = p_start; p <= p_end; p++) {
                            if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                phys_list.push_back(p);
                            }
                        }
                    } catch (...) {
                        warnings.push_back("ggml-hex: failed to parse physical range in '" + p_part + "'");
                    }
                } else {
                    try {
                        int p = std::stoi(p_part);
                        if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                            phys_list.push_back(p);
                        }
                    } catch (...) {
                        warnings.push_back("ggml-hex: failed to parse physical index in '" + p_part + "'");
                    }
                }
            }

            if (phys_list.empty()) {
                phys_list.push_back(0);
            }

            if (out_devices.size() < GGML_HEXAGON_MAX_SESSIONS) {
                ggml_hexagon_device_config d;
                d.name         = dev_name;
                d.physical_idx = phys_list[0];
                d.virtual_idx  = virt;
                for (size_t k = 1; k < phys_list.size(); k++) {
                    ggml_hexagon_device_config sub;
                    sub.physical_idx = phys_list[k];
                    sub.virtual_idx  = virt;
                    sub.name         = "HTP" + std::to_string(phys_list[k]) + ":" + std::to_string(virt);
                    d.mdev_group.push_back(std::move(sub));
                }
                out_devices.push_back(std::move(d));
            } else {
                warnings.push_back("ggml-hex: max sessions limit reached (" +
                                   std::to_string(GGML_HEXAGON_MAX_SESSIONS) +
                                   "), ignoring device " + item);
            }
        } else if (item.rfind("HTP", 0) == 0) {
            std::string rest = item.substr(3);
            size_t colon_pos = rest.find(':');
            int phys = 0;
            int virt = 0;
            try {
                if (colon_pos == std::string::npos) {
                    phys = std::stoi(rest);
                    virt = 0;
                } else {
                    phys = std::stoi(rest.substr(0, colon_pos));
                    virt = std::stoi(rest.substr(colon_pos + 1));
                }
            } catch (...) {
                warnings.push_back("ggml-hex: failed to parse device index in '" + item + "'");
                continue;
            }

            if (out_devices.size() < GGML_HEXAGON_MAX_SESSIONS) {
                ggml_hexagon_device_config d;
                d.physical_idx = phys;
                d.virtual_idx  = virt;
                d.name         = colon_pos == std::string::npos
                    ? "HTP" + std::to_string(phys)
                    : "HTP" + std::to_string(phys) + ":" + std::to_string(virt);
                out_devices.push_back(std::move(d));
            } else {
                warnings.push_back("ggml-hex: max sessions limit reached (" +
                                   std::to_string(GGML_HEXAGON_MAX_SESSIONS) +
                                   "), ignoring device " + item);
            }
        } else {
            warnings.push_back("ggml-hex: invalid device name format '" + item + "', must start with HTP");
        }
    }
}

void note_override(ggml_hexagon_config & cfg, const char * key, const std::string & val) {
    cfg.non_default_overrides.push_back(std::string(key) + "=" + val);
}

// Strict unsigned-to-int parser for non-negative integer env knobs: rejects
// negative values, non-numeric/trailing garbage, ERANGE overflow, and > INT_MAX.
bool parse_nonneg_int(const char * raw, int & out) {
    if (!raw) {
        return false;
    }
    const char * p = raw;
    while (*p != '\0' && std::isspace((unsigned char) *p)) {
        ++p;
    }
    if (*p == '\0' || *p == '-') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long val = std::strtoul(p, &end, 0);
    if (errno == ERANGE || end == p || !end) {
        return false;
    }
    while (*end != '\0' && std::isspace((unsigned char) *end)) {
        ++end;
    }
    if (*end != '\0' || val > (unsigned long) INT_MAX) {
        return false;
    }
    out = (int) val;
    return true;
}

} // namespace

size_t ggml_hexagon_config_parse_size(const char * str, size_t default_unit) {
    if (!str || str[0] == '\0') {
        return 0;
    }
    errno = 0;
    char * end = nullptr;
    const double val = std::strtod(str, &end);
    if (end == str || errno == ERANGE || !std::isfinite(val) || val < 0.0) {
        return 0;
    }
    double mult = (double) default_unit;
    if (end && *end) {
        while (*end == ' ') end++;
        if (*end == 'k' || *end == 'K') {
            mult = 1024.0;
        } else if (*end == 'm' || *end == 'M') {
            mult = 1024.0 * 1024.0;
        } else if (*end == 'g' || *end == 'G') {
            mult = 1024.0 * 1024.0 * 1024.0;
        }
    }
    const double scaled = val * mult;
    if (!std::isfinite(scaled) || scaled < 0.0 || scaled >= (double) std::numeric_limits<size_t>::max()) {
        return 0;
    }
    return (size_t) scaled;
}

int ggml_hexagon_power_mode_from_str(const char * s) {
    if (!s || !*s) {
        return -1;
    }
    for (const auto & e : kPowerModeNames) {
#if defined(_MSC_VER)
        if (_stricmp(s, e.first) == 0) {
#else
        if (strcasecmp(s, e.first) == 0) {
#endif
            return e.second;
        }
    }
    return -1;
}

const char * ggml_hexagon_power_mode_to_str(int mode) {
    for (const auto & e : kPowerModeNames) {
        if (e.second == mode) {
            return e.first;
        }
    }
    return "unknown";
}

int ggml_hexagon_config_parse_arch_override(
        const ggml_hexagon_env_lookup_fn & lookup,
        bool * has_override,
        std::vector<std::string> * warnings) {
    if (has_override) {
        *has_override = false;
    }
    const char * raw = ggml_hexagon_cfg_lookup_raw("GGML_HEXAGON_ARCH", lookup);
    if (!raw || !*raw) {
        return 0;
    }
    const char * p = raw;
    if (p[0] == 'v' || p[0] == 'V') {
        p++;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(p, &end, 0);
    if (end == p || !end || *end != '\0') {
        if (warnings) {
            warnings->push_back(std::string("ggml-hex: invalid GGML_HEXAGON_ARCH='") + raw + "', falling back to auto-detect");
        }
        return 0;
    }
    if (has_override) {
        *has_override = true;
    }
    return (int) v;
}

ggml_hexagon_config ggml_hexagon_config_parse(
        int resolved_arch,
        const ggml_hexagon_env_lookup_fn & lookup,
        bool is_android) {
    ggml_hexagon_config cfg;
    cfg.arch = resolved_arch;

    auto env = [&](const char * name) -> const char * {
        return ggml_hexagon_cfg_lookup_raw(name, lookup);
    };

    const char * str_arch = env("GGML_HEXAGON_ARCH");
    if (str_arch && *str_arch) {
        bool arch_valid = false;
        (void) ggml_hexagon_config_parse_arch_override(lookup, &arch_valid, &cfg.warnings);
        if (arch_valid) {
            note_override(cfg, "GGML_HEXAGON_ARCH", "v" + std::to_string(cfg.arch));
        }
    }

    if (const char * lib_dir = ggml_hexagon_cfg_resolve_libhtp_dir(lookup)) {
        note_override(cfg, "GGML_HEXAGON_LIBHTP_DIR", lib_dir);
    }

    // Arch-dependent defaults.
    const size_t default_vmem  = cfg.arch >= 75 ? HTP_OP_MAX_VMEM_DEFAULT : 3000ul * kMiB;
    const bool   default_dma64 = cfg.arch > 79;
    cfg.vmem  = default_vmem;
    cfg.dma64 = default_dma64;

    if (const char * str_dma64 = env("GGML_HEXAGON_DMA64")) {
        cfg.dma64 = (cfg.arch > 79) && (std::atoi(str_dma64) != 0);
        if (cfg.dma64 != default_dma64) {
            note_override(cfg, "GGML_HEXAGON_DMA64", cfg.dma64 ? "1" : "0");
        }
    }

    if (const char * str_opfilter = env("GGML_HEXAGON_OPFILTER"); str_opfilter && *str_opfilter) {
        cfg.opfilter = str_opfilter;
        note_override(cfg, "GGML_HEXAGON_OPFILTER", cfg.opfilter);
    }

    if (const char * str_verbose = env("GGML_HEXAGON_VERBOSE")) {
        cfg.verbose = std::atoi(str_verbose);
        if (cfg.verbose != 0) note_override(cfg, "GGML_HEXAGON_VERBOSE", std::to_string(cfg.verbose));
    }

    if (const char * str_opbatch = env("GGML_HEXAGON_OPBATCH"); str_opbatch && *str_opbatch) {
        int parsed = 0;
        if (parse_nonneg_int(str_opbatch, parsed)) {
            cfg.opbatch = parsed;
            if (cfg.opbatch != 2048) note_override(cfg, "GGML_HEXAGON_OPBATCH", std::to_string(cfg.opbatch));
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: GGML_HEXAGON_OPBATCH='") + str_opbatch +
                                   "' is invalid, keeping default " + std::to_string(cfg.opbatch));
        }
    }

    if (const char * str_opqueue = env("GGML_HEXAGON_OPQUEUE"); str_opqueue && *str_opqueue) {
        int parsed = 0;
        if (parse_nonneg_int(str_opqueue, parsed)) {
            cfg.opqueue = parsed;
            if (cfg.opqueue != 8) note_override(cfg, "GGML_HEXAGON_OPQUEUE", std::to_string(cfg.opqueue));
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: GGML_HEXAGON_OPQUEUE='") + str_opqueue +
                                   "' is invalid, keeping default " + std::to_string(cfg.opqueue));
        }
    }

    const int default_optrace = cfg.opbatch * HTP_TRACE_MAX_EVENTS + 131072;
    cfg.optrace = default_optrace;
    if (const char * str_optrace = env("GGML_HEXAGON_OPTRACE"); str_optrace && *str_optrace) {
        int parsed = 0;
        if (parse_nonneg_int(str_optrace, parsed)) {
            cfg.optrace = parsed;
            if (cfg.optrace != default_optrace) note_override(cfg, "GGML_HEXAGON_OPTRACE", std::to_string(cfg.optrace));
        } else {
            cfg.warnings.push_back(std::string("ggml-hex: GGML_HEXAGON_OPTRACE='") + str_optrace +
                                   "' is invalid, keeping default " + std::to_string(default_optrace));
        }
    }

    if (const char * str_oppoll = env("GGML_HEXAGON_OPPOLL"); str_oppoll && *str_oppoll) {
        char * end = nullptr;
        const long parsed = std::strtol(str_oppoll, &end, 0);
        if (end == str_oppoll || !end || *end != '\0') {
            cfg.warnings.push_back(std::string("ggml-hex: GGML_HEXAGON_OPPOLL='") + str_oppoll +
                                   "' is not an integer, using 0 (block)");
            cfg.oppoll = 0;
        } else {
            bool clamped = false;
            cfg.oppoll = ggml_hexagon_oppoll_normalize(parsed, clamped);
            if (clamped) {
                cfg.warnings.push_back(std::string("ggml-hex: GGML_HEXAGON_OPPOLL=") + str_oppoll +
                                       " is unsupported, using 2 (auto)");
            }
        }
        if (cfg.oppoll != 0) note_override(cfg, "GGML_HEXAGON_OPPOLL", std::to_string(cfg.oppoll));
    }

    if (const char * str_opfusion = env("GGML_HEXAGON_OPFUSION")) {
        const char * p = str_opfusion;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == '-' || *p == '\0') {
            cfg.opfusion = 0;
        } else {
            cfg.opfusion = std::strtoull(p, nullptr, 0);
        }
        if (cfg.opfusion != 1) {
            std::ostringstream oss;
            oss << "0x" << std::hex << cfg.opfusion;
            note_override(cfg, "GGML_HEXAGON_OPFUSION", oss.str());
        }
    }

    if (const char * str_vtcm_pin = env("GGML_HEXAGON_VTCM_PIN")) {
        cfg.vtcm_pin = std::atoi(str_vtcm_pin);
        if (cfg.vtcm_pin != 1) note_override(cfg, "GGML_HEXAGON_VTCM_PIN", std::to_string(cfg.vtcm_pin));
    }

    if (const char * str_q4_b = env("LLAMA_Q4_DSP_BOUNDARY")) {
        cfg.q4_dsp_boundary = (str_q4_b[0] >= '1' && str_q4_b[0] <= '7' && str_q4_b[1] == '\0')
            ? (str_q4_b[0] - '0') : 0;
        if (cfg.q4_dsp_boundary != 0) {
            note_override(cfg, "LLAMA_Q4_DSP_BOUNDARY", std::to_string(cfg.q4_dsp_boundary));
        }
    }

    if (const char * str_q4_mask = env("LLAMA_Q4_BOUNDARY_OP_MASK"); str_q4_mask && *str_q4_mask) {
        char * end = nullptr;
        const long mask = std::strtol(str_q4_mask, &end, 10);
        if (end == str_q4_mask || !end || *end != '\0' || mask < 0 || mask > 63) {
            throw std::invalid_argument("invalid Q4 boundary op mask");
        }
        cfg.q4_boundary_op_mask = (int) mask;
        if (cfg.q4_boundary_op_mask != 0) {
            note_override(cfg, "LLAMA_Q4_BOUNDARY_OP_MASK", std::to_string(cfg.q4_boundary_op_mask));
        }
    }

    if (const char * v = env("GGML_HEXAGON_FUSE_WNORM")) {
        cfg.fuse_wnorm = std::atoi(v);
        if (cfg.fuse_wnorm != 1) note_override(cfg, "GGML_HEXAGON_FUSE_WNORM", std::to_string(cfg.fuse_wnorm));
    }
    if (const char * v = env("GGML_HEXAGON_FUSE_ROUTER")) {
        cfg.fuse_router = std::atoi(v);
        if (cfg.fuse_router != 1) note_override(cfg, "GGML_HEXAGON_FUSE_ROUTER", std::to_string(cfg.fuse_router));
    }
    if (const char * v = env("GGML_HEXAGON_FUSE_ATTN_ROPE")) {
        cfg.fuse_attn_rope = std::atoi(v);
        if (cfg.fuse_attn_rope != 1) note_override(cfg, "GGML_HEXAGON_FUSE_ATTN_ROPE", std::to_string(cfg.fuse_attn_rope));
    }
    if (const char * v = env("GGML_HEXAGON_FUSE_QSA_EXPAND_ADD")) {
        cfg.fuse_qsa_expand_add = std::atoi(v);
        if (cfg.fuse_qsa_expand_add != 1) note_override(cfg, "GGML_HEXAGON_FUSE_QSA_EXPAND_ADD", std::to_string(cfg.fuse_qsa_expand_add));
    }
    if (ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx(lookup)) {
        note_override(cfg, "GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "1");
    }

    if (const char * v = env("GGML_HEXAGON_RT_REPACK")) {
        cfg.rt_repack = std::atoi(v);
        if (cfg.rt_repack != 1) note_override(cfg, "GGML_HEXAGON_RT_REPACK", std::to_string(cfg.rt_repack));
    }

    if (const char * v = env("GGML_HEXAGON_OPBUFSTAT")) {
        cfg.opbufstat = (std::atoi(v) != 0) ? 1 : 0;
        if (cfg.opbufstat != 0) note_override(cfg, "GGML_HEXAGON_OPBUFSTAT", "1");
    }

    {
        const char * str_gc = env("GGML_HEXAGON_GRAPH_CACHE_ENTRIES");
        bool invalid = false;
        bool clamped = false;
        cfg.graph_cache_entries = (int) ggml_hexagon_graph_cache_capacity(str_gc, invalid, clamped);
        if (invalid) {
            cfg.warnings.push_back(
                std::string("ggml-hex: GGML_HEXAGON_GRAPH_CACHE_ENTRIES='") +
                (str_gc ? str_gc : "") + "' is not a positive integer, using " +
                std::to_string(GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES));
        } else if (clamped) {
            cfg.warnings.push_back(
                std::string("ggml-hex: GGML_HEXAGON_GRAPH_CACHE_ENTRIES='") +
                (str_gc ? str_gc : "") + "' exceeds " +
                std::to_string(GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES) + ", clamping to " +
                std::to_string(GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES));
        }
        if (cfg.graph_cache_entries != (int) GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES) {
            note_override(cfg, "GGML_HEXAGON_GRAPH_CACHE_ENTRIES", std::to_string(cfg.graph_cache_entries));
        }
    }

    if (const char * v = env("GGML_HEXAGON_COMPILED_BATCH_CACHE")) {
        cfg.compiled_batch_cache = (std::atoi(v) != 0) ? 1 : 0;
        if (cfg.compiled_batch_cache != 1) note_override(cfg, "GGML_HEXAGON_COMPILED_BATCH_CACHE", "0");
    }

    if (const char * v = env("GGML_HEXAGON_ETM")) {
        cfg.etm = std::atoi(v);
        if (cfg.etm != 0) note_override(cfg, "GGML_HEXAGON_ETM", std::to_string(cfg.etm));
    }

    if (const char * str_pm = env("GGML_HEXAGON_POWER_MODE"); str_pm && *str_pm) {
        const int m = ggml_hexagon_power_mode_from_str(str_pm);
        if (m < 0) {
            cfg.warnings.push_back(std::string("ggml-hex: unknown GGML_HEXAGON_POWER_MODE '") +
                                   str_pm + "', falling back to 'burst'");
        } else {
            cfg.power_mode = m;
            if (cfg.power_mode != HTP_POWER_MODE_BURST) {
                note_override(cfg, "GGML_HEXAGON_POWER_MODE", ggml_hexagon_power_mode_to_str(cfg.power_mode));
            }
        }
    }

    if (const char * v = env("GGML_HEXAGON_NHVX"); v && *v) {
        cfg.nhvx = (size_t) std::strtoul(v, nullptr, 0);
        if (cfg.nhvx != 0) note_override(cfg, "GGML_HEXAGON_NHVX", std::to_string(cfg.nhvx));
    }
    if (const char * v = env("GGML_HEXAGON_NHMX"); v && *v) {
        cfg.nhmx = std::atoi(v);
        if (cfg.nhmx != 1) note_override(cfg, "GGML_HEXAGON_NHMX", std::to_string(cfg.nhmx));
    }
    if (const char * v = env("GGML_HEXAGON_VTCM_SIZE"); v && *v) {
        cfg.vtcm_size = ggml_hexagon_config_parse_size(v);
        if (cfg.vtcm_size != 0) note_override(cfg, "GGML_HEXAGON_VTCM_SIZE", std::to_string(cfg.vtcm_size));
    }
    if (const char * v = env("GGML_HEXAGON_MM_SELECT")) {
        cfg.mm_select = std::atoi(v);
        if (cfg.mm_select != 2) note_override(cfg, "GGML_HEXAGON_MM_SELECT", std::to_string(cfg.mm_select));
    }

    cfg.moe_hmx_pipeline = ggml_hexagon_cfg_resolve_moe_hmx_pipeline(true, lookup);
    if (!cfg.moe_hmx_pipeline) {
        note_override(cfg, "GGML_HEXAGON_MOE_HMX_PIPELINE", "0");
    }

    auto & hmx = cfg.int_hmx;
    if (const char * v = env("GGML_HEXAGON_INT_HMX"); v && *v && std::strcmp(v, "0")) {
        hmx.automatic = !std::strcmp(v, "auto");
        if (hmx.automatic || !std::strcmp(v, "1") || !std::strcmp(v, "2048")) {
            hmx.group_tiles = 64;
        } else if (!std::strcmp(v, "4096")) {
            hmx.group_tiles = 128;
        } else if (!std::strcmp(v, "1024")) {
            hmx.group_tiles = 32;
        } else if (!std::strcmp(v, "512")) {
            hmx.group_tiles = 16;
        } else if (!std::strcmp(v, "256")) {
            hmx.group_tiles = 8;
        } else {
            cfg.warnings.emplace_back("ggml-hex: invalid GGML_HEXAGON_INT_HMX, disabling integer HMX");
        }
        if (hmx.group_tiles) note_override(cfg, "GGML_HEXAGON_INT_HMX", v);
    }
    if (const char * v = env("GGML_HEXAGON_INT_HMX_MOE"); v && *v && std::strcmp(v, "0")) {
        using scope = ggml_hexagon_int_hmx_config::scope;
        if (!std::strcmp(v, "1")) {
            hmx.projections = scope::both;
        } else if (!std::strcmp(v, "only")) {
            hmx.projections = scope::experts;
        } else {
            cfg.warnings.emplace_back("ggml-hex: invalid GGML_HEXAGON_INT_HMX_MOE, keeping routed experts unchanged");
        }
        if (hmx.projections != scope::dense) note_override(cfg, "GGML_HEXAGON_INT_HMX_MOE", v);
    }
    if (const char * v = env("GGML_HEXAGON_INT_HMX_FWHT"); v && *v && std::strcmp(v, "0")) {
        hmx.fwht = !std::strcmp(v, "1");
        if (hmx.fwht) {
            note_override(cfg, "GGML_HEXAGON_INT_HMX_FWHT", v);
        } else {
            cfg.warnings.emplace_back("ggml-hex: invalid GGML_HEXAGON_INT_HMX_FWHT, disabling FWHT");
        }
    }

    // Keep the KV snapshot namespace in sync with the matmul dispatch gate.
    if (hmx.group_tiles && (cfg.nhmx <= 0 || cfg.mm_select < 2)) {
        hmx = {};
        cfg.warnings.emplace_back("ggml-hex: HMX matmul disabled, ignoring GGML_HEXAGON_INT_HMX");
    }

    if (const char * v = env("GGML_HEXAGON_MOE_HMX_SERIAL")) {
        cfg.moe_hmx_serial = (std::strcmp(v, "1") == 0);
        if (cfg.moe_hmx_serial) note_override(cfg, "GGML_HEXAGON_MOE_HMX_SERIAL", "1");
    }

    if (const char * v = env("GGML_HEXAGON_HMX_SMALLM_PIPELINE"); v && *v) {
        cfg.hmx_smallm_pipeline = (std::atoi(v) != 0);
        if (!cfg.hmx_smallm_pipeline) note_override(cfg, "GGML_HEXAGON_HMX_SMALLM_PIPELINE", "0");
    }

    {
        const char * v4  = env("GGML_HEXAGON_4ROW");
        const char * vq2 = env("GGML_HEXAGON_Q2K_4ROW");
        if (v4 && *v4) {
            cfg.disable_vec_dot_32x4 = (std::atoi(v4) == 0);
            if (cfg.disable_vec_dot_32x4) note_override(cfg, "GGML_HEXAGON_4ROW", "0");
        } else if (vq2 && *vq2) {
            cfg.warnings.push_back("DEPRECATED: GGML_HEXAGON_Q2K_4ROW is deprecated; use GGML_HEXAGON_4ROW instead");
            cfg.disable_vec_dot_32x4 = (std::atoi(vq2) == 0);
            if (cfg.disable_vec_dot_32x4) note_override(cfg, "GGML_HEXAGON_Q2K_4ROW", "0");
        }
    }

    {
        const char * str_moe_hvx_max = env("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS");
        bool invalid = false;
        cfg.mm_moe_hvx_first_max_nrows = ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(0, lookup, &invalid);
        if (invalid && str_moe_hvx_max) {
            cfg.warnings.push_back(
                std::string("ggml-hex: GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS='") + str_moe_hvx_max +
                "' is not an integer in [4, 4096], using auto");
        }
        if (cfg.mm_moe_hvx_first_max_nrows != 0) {
            note_override(cfg, "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS", std::to_string(cfg.mm_moe_hvx_first_max_nrows));
        }
    }

    if (const char * v = env("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS")) {
        cfg.has_mm_dense_hvx_override = true;
        cfg.mm_dense_hvx_max_rows     = std::atoi(v);
        if (cfg.mm_dense_hvx_max_rows != -1) {
            note_override(cfg, "GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS", std::to_string(cfg.mm_dense_hvx_max_rows));
        }
    }

    if (const char * v = env("GGML_HEXAGON_FA_SELECT")) {
        cfg.fa_select = std::atoi(v);
        if (cfg.fa_select != 2) note_override(cfg, "GGML_HEXAGON_FA_SELECT", std::to_string(cfg.fa_select));
    }
    if (const char * v = env("GGML_HEXAGON_FA_SPLIT")) {
        cfg.fa_split = std::atoi(v);
        if (cfg.fa_split != 1) note_override(cfg, "GGML_HEXAGON_FA_SPLIT", std::to_string(cfg.fa_split));
    }
    if (const char * v = env("GGML_HEXAGON_LI_SELECT")) {
        cfg.li_select = std::atoi(v);
        if (cfg.li_select != 2) note_override(cfg, "GGML_HEXAGON_LI_SELECT", std::to_string(cfg.li_select));
    }
    if (const char * v = env("GGML_HEXAGON_GDN_SELECT")) {
        cfg.gdn_select = std::atoi(v);
        if (cfg.gdn_select != 2) note_override(cfg, "GGML_HEXAGON_GDN_SELECT", std::to_string(cfg.gdn_select));
    }
    if (const char * v = env("GGML_HEXAGON_AR_SELECT")) {
        cfg.ar_select = std::atoi(v);
        if (cfg.ar_select != 2) note_override(cfg, "GGML_HEXAGON_AR_SELECT", std::to_string(cfg.ar_select));
    }
    if (const char * v = env("GGML_HEXAGON_AR_SCATTER")) {
        cfg.ar_scatter = std::atoi(v);
        if (cfg.ar_scatter != 1) note_override(cfg, "GGML_HEXAGON_AR_SCATTER", std::to_string(cfg.ar_scatter));
    }

    if (const char * str_mbuf = env("GGML_HEXAGON_MBUF")) {
        const char * p = str_mbuf;
        for (int idx = 0; idx < 3 && p && *p; idx++) {
            while (*p == ' ') p++;
            const char * comma = std::strchr(p, ',');
            size_t len = comma ? (size_t) (comma - p) : std::strlen(p);
            while (len > 0 && p[len - 1] == ' ') len--;
            if (len > 0) {
                std::string token(p, len);
                if (idx == 0) cfg.mbuf_dyn    = ggml_hexagon_config_parse_size(token.c_str());
                if (idx == 1) cfg.mbuf_static = ggml_hexagon_config_parse_size(token.c_str());
                if (idx == 2) cfg.mbuf_total  = ggml_hexagon_config_parse_size(token.c_str());
            }
            if (!comma) break;
            p = comma + 1;
        }
        if (cfg.mbuf_dyn != 512ul * kMiB || cfg.mbuf_static != 1024ul * kMiB || cfg.mbuf_total != 0) {
            note_override(cfg, "GGML_HEXAGON_MBUF",
                          std::to_string(cfg.mbuf_dyn / kMiB) + "M," +
                          std::to_string(cfg.mbuf_static / kMiB) + "M," +
                          std::to_string(cfg.mbuf_total / kMiB) + "M");
        }
    }

    if (const char * str_vmem = env("GGML_HEXAGON_VMEM"); str_vmem && *str_vmem) {
        cfg.vmem = ggml_hexagon_config_parse_size(str_vmem);
        if (cfg.vmem != default_vmem) {
            note_override(cfg, "GGML_HEXAGON_VMEM", std::to_string(cfg.vmem / kMiB) + "M");
        }
    }

    if (const char * str_hostbuf = env("GGML_HEXAGON_HOSTBUF")) {
        cfg.hostbuf = (std::atoi(str_hostbuf) != 0);
        if (!cfg.hostbuf) note_override(cfg, "GGML_HEXAGON_HOSTBUF", "0");
    }

    if (const char * str_rtt = env("GGML_HEXAGON_RTT_TRACE"); str_rtt && *str_rtt) {
        cfg.rtt_trace = str_rtt;
        note_override(cfg, "GGML_HEXAGON_RTT_TRACE", cfg.rtt_trace);
    }
    if (const char * str_rtt_v2 = env("GGML_HEXAGON_RTT_TRACE_V2")) {
        cfg.rtt_trace_v2 = (std::atoi(str_rtt_v2) != 0) ? 1 : 0;
        if (cfg.rtt_trace_v2 != 0) note_override(cfg, "GGML_HEXAGON_RTT_TRACE_V2", "1");
    }

    cfg.trace_buf = ggml_hexagon_cfg_resolve_bool_flag("GGML_HEXAGON_TRACE_BUF", false, lookup);
    if (cfg.trace_buf) note_override(cfg, "GGML_HEXAGON_TRACE_BUF", "1");

    cfg.moe_resize_profile = ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_RESIZE_PROFILE", false, lookup);
    if (cfg.moe_resize_profile) note_override(cfg, "LLAMA_MOE_RESIZE_PROFILE", "1");

    cfg.test_fail_k8_map = ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_TEST_FAIL_K8_MAP", false, lookup);
    if (cfg.test_fail_k8_map) note_override(cfg, "LLAMA_MOE_TEST_FAIL_K8_MAP", "1");

    if (const char * p = env("LLAMA_Q4_DSP_PROFILE_PATH"); p && *p) {
        cfg.q4_dsp_profile_path = p;
        note_override(cfg, "LLAMA_Q4_DSP_PROFILE_PATH", cfg.q4_dsp_profile_path);
    }
    if (const char * p = env("LLAMA_Q4_FA_NUMERICS"); p && *p) {
        cfg.q4_fa_numerics = std::atoi(p);
        if (cfg.q4_fa_numerics != 0) note_override(cfg, "LLAMA_Q4_FA_NUMERICS", std::to_string(cfg.q4_fa_numerics));
    }
    if (const char * p = env("LLAMA_Q4_FA_FIXED_BC"); p && *p) {
        cfg.q4_fa_fixed_bc = std::atoi(p);
        if (cfg.q4_fa_fixed_bc != 0) note_override(cfg, "LLAMA_Q4_FA_FIXED_BC", std::to_string(cfg.q4_fa_fixed_bc));
    }
    if (const char * p = env("LLAMA_Q4_INDEXER_NUMERICS"); p && *p) {
        cfg.q4_indexer_numerics = std::atoi(p);
        if (cfg.q4_indexer_numerics != 0) note_override(cfg, "LLAMA_Q4_INDEXER_NUMERICS", std::to_string(cfg.q4_indexer_numerics));
    }
    if (!ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(lookup)) {
        note_override(cfg, "LLAMA_Q4_GDN_DIRECT_SLOT", "0");
    }

    // Adaptive DMA transfer pacing configuration.
    cfg.dma_bw = htp_bw_config_from_lookup(lookup);
    if (cfg.dma_bw.pace_mode != 0) note_override(cfg, "GGML_HEXAGON_DMA_PACE_MODE", std::to_string(cfg.dma_bw.pace_mode));
    if (cfg.dma_bw.pace_force != 0) note_override(cfg, "GGML_HEXAGON_DMA_PACE_FORCE", std::to_string(cfg.dma_bw.pace_force));

    // Device topology (GGML_HEXAGON_DEVICES with deprecated GGML_HEXAGON_NDEV fallback).
    const char * str_devices = env("GGML_HEXAGON_DEVICES");
    const char * str_ndev    = env("GGML_HEXAGON_NDEV");
    if ((!str_devices || !*str_devices) && str_ndev && *str_ndev) {
        cfg.warnings.push_back("DEPRECATED: GGML_HEXAGON_NDEV is deprecated. use GGML_HEXAGON_DEVICES instead");
        str_devices = str_ndev;
    }
    parse_devices_spec(str_devices, cfg.devices, cfg.warnings);
    if (is_android && cfg.arch < 75 && cfg.devices.size() > 1) {
        cfg.devices.resize(1);
        cfg.warnings.push_back("ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.");
    }
    if (str_devices && *str_devices && !(cfg.devices.size() == 1 && cfg.devices[0].name == "HTP0" && cfg.devices[0].mdev_group.empty())) {
        note_override(cfg, "GGML_HEXAGON_DEVICES", str_devices);
    }

    // Profiling mode / custom 8-event PMU list.
    if (const char * str_profile = env("GGML_HEXAGON_PROFILE"); str_profile && *str_profile) {
        cfg.has_profile_override = true;
        std::vector<uint32_t> vals;
        if (!parse_u32_list(str_profile, vals)) {
            cfg.profile = 0;
            cfg.pmu_evt.clear();
            cfg.warnings.push_back(std::string("ggml-hex: invalid GGML_HEXAGON_PROFILE='") + str_profile + "', disabling profiling");
        } else if (vals.size() == 1) {
            if (htp_prof_mode_is_valid(vals[0])) {
                cfg.profile = (int) vals[0];
                if (cfg.profile == HTP_PROF_BASIC || cfg.profile == HTP_PROF_TRACE) {
                    cfg.pmu_evt.clear();
                }
            } else {
                cfg.profile = HTP_PROF_DISABLED;
                cfg.pmu_evt.clear();
                cfg.warnings.push_back(std::string("ggml-hex: unsupported GGML_HEXAGON_PROFILE='") + str_profile + "' (expected 0..3 or 8 PMU events), disabling profiling");
            }
        } else if (vals.size() == 8) {
            cfg.profile = 2;
            cfg.pmu_evt = std::move(vals);
        } else {
            cfg.profile = 0;
            cfg.pmu_evt.clear();
            cfg.warnings.push_back(std::string("ggml-hex: unsupported GGML_HEXAGON_PROFILE='") + str_profile + "' (expected 1 mode or 8 PMU events), disabling profiling");
        }
        if (cfg.profile != 0) {
            note_override(cfg, "GGML_HEXAGON_PROFILE", std::to_string(cfg.profile));
        }
    }

    // Opt-in one-shot non-fatal DSP error fault-injection hook (dormant = 0 unless explicitly set).
    if (const char * str_inject = env("GGML_HEXAGON_TEST_INJECT_ERROR_ONCE"); str_inject && *str_inject) {
        const char * p = str_inject;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        errno = 0;
        char * end = nullptr;
        const long parsed = std::strtol(p, &end, 10);
        while (end && (*end == ' ' || *end == '\t')) {
            ++end;
        }
        if (errno != 0 || end == p || !end || *end != '\0' || parsed < 0 || parsed > 15) {
            cfg.test_inject_error_once = 0;
            cfg.warnings.push_back(std::string("ggml-hex: invalid GGML_HEXAGON_TEST_INJECT_ERROR_ONCE='") +
                                   str_inject + "', ignoring (expected 0 or non-fatal HTP_STATUS 2..15 excl. 6)");
        } else if (parsed == 0) {
            cfg.test_inject_error_once = 0;
        } else if (ggml_hexagon_is_valid_test_inject_status((uint32_t) parsed)) {
            cfg.test_inject_error_once = (uint32_t) parsed;
            note_override(cfg, "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE", std::to_string(parsed));
        } else {
            cfg.test_inject_error_once = 0;
            cfg.warnings.push_back(std::string("ggml-hex: unsupported GGML_HEXAGON_TEST_INJECT_ERROR_ONCE='") +
                                   str_inject + "', ignoring (must be non-fatal HTP_STATUS error 2..15 excl. 6)");
        }
    }

    if (cfg.int_hmx.group_tiles) {
        cfg.int_hmx_policy = ggml_hexagon_config_int_hmx_policy(cfg);
    }
    return cfg;
}

std::string ggml_hexagon_config_format_summary(const ggml_hexagon_config & cfg) {
    std::ostringstream oss;
    oss << "[hexagon-cfg]"
        << " arch=v" << cfg.arch
        << " ndev=" << cfg.devices.size()
        << " nhvx=" << cfg.nhvx
        << " nhmx=" << cfg.nhmx
        << " dma64=" << (cfg.dma64 ? 1 : 0)
        << " vmem=" << (cfg.vmem / kMiB) << "MiB"
        << " power=" << ggml_hexagon_power_mode_to_str(cfg.power_mode)
        << " oppoll=" << cfg.oppoll
        << " opfusion=0x" << std::hex << cfg.opfusion << std::dec
        << " vtcm_pin=" << cfg.vtcm_pin
        << " graph_cache=" << cfg.graph_cache_entries
        << " cbc=" << cfg.compiled_batch_cache
        << " dma_pace=" << cfg.dma_bw.pace_mode;

    oss << " overrides=";
    if (cfg.non_default_overrides.empty()) {
        oss << "none";
    } else {
        for (size_t i = 0; i < cfg.non_default_overrides.size(); ++i) {
            if (i > 0) oss << ',';
            oss << cfg.non_default_overrides[i];
        }
    }
    return oss.str();
}
