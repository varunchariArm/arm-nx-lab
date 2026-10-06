// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <executorch/runtime/executor/method.h>
namespace nx_nss {
int run(executorch::runtime::Method& method, const char* sequence,
        const char* shaders, const char* output, bool benchmark = false, const char* backend = "VgfBackend");
}
