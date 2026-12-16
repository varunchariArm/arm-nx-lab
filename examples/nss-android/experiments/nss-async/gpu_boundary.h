#pragma once
#include <array>
#include <executorch/backends/arm/runtime/VGFPreparedExecution.h>
namespace executorch::backends::vgf {
// Application adapter for the retained NSS shader harness, not a backend API.
using NssBoundaryBuffer = VgfGpuBufferView;
struct NssBoundaryLease {
  VgfPreparedExecution *execution = nullptr;
  VkDevice device = VK_NULL_HANDLE;
  std::array<VgfGpuBufferView, 3> buffers;
};
} // namespace executorch::backends::vgf
