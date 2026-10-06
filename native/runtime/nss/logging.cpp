// SPDX-License-Identifier: Apache-2.0
#include "logging.h"
#include <executorch/runtime/platform/platform.h>
#include <atomic>
#include <cstdio>
#include <cstring>
namespace {
std::atomic<bool> quiet{false};
std::atomic<size_t> calls{0};
}
namespace nx_nss {
void benchmark_logging(bool enabled) { quiet.store(enabled); }
size_t delegate_calls() { return calls.load(); }
}
void et_pal_emit_log_message(et_timestamp_t, et_pal_log_level_t level,
    const char* file, const char*, size_t line, const char* message, size_t length) {
  if (std::strstr(file, "VGFBackend") && std::strstr(message, "VGF execute:")) ++calls;
  if (quiet.load() && level != kError && level != kFatal) return;
  std::fprintf(stderr, "%c %s:%zu %.*s\n", static_cast<char>(level), file, line,
               static_cast<int>(length), message);
  std::fflush(stderr);
}
