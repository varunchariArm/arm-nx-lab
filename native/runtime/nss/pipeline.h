// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "contracts.h"
#include <functional>
namespace nx_nss {
using ExecuteCore = std::function<double(const Bytes&, Bytes&, Bytes&)>;
// Inference is supplied only by the ExecuTorch Method adapter. This module
// contains Vulkan image processing and has no VGF graph dispatch code.
Json run_pipeline(const std::filesystem::path& sequence,
                  const std::filesystem::path& shaders,
                  const std::filesystem::path& output,
                  const ExecuteCore& execute, bool benchmark = false, const std::string& backend = "VgfBackend");
} // namespace nx_nss
