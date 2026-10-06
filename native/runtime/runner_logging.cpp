// SPDX-License-Identifier: Apache-2.0
#include <executorch/runtime/platform/platform.h>
#include <cstdio>

void et_pal_emit_log_message(
    et_timestamp_t, et_pal_log_level_t level, const char* filename,
    const char*, size_t line, const char* message, size_t length) {
    std::fprintf(stderr, "%c %s:%zu %.*s\n", static_cast<char>(level),
                 filename, line, static_cast<int>(length), message);
    std::fflush(stderr);
}
