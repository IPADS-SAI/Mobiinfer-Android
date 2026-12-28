#pragma once

#include "test-moe-fixture.h"

#include <sys/stat.h>

namespace moe_test {

inline bool path_is_file(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline bool path_is_dir(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline std::string join_path(const std::string & dir, const char * leaf) {
    if (dir.empty()) {
        return {};
    }
    if (dir.back() == '/') {
        return dir + leaf;
    }
    return dir + "/" + leaf;
}

} // namespace moe_test
