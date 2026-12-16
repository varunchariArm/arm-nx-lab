#pragma once
#include "contracts.h"
#include <functional>
namespace executorch::backends::vgf {
struct NssBoundaryLease;
}
namespace nx_nss {
struct ByteView {
  const uint8_t *pointer = nullptr;
  size_t length = 0;
  const uint8_t *data() const { return pointer; }
  size_t size() const { return length; }
};
struct CoreResult {
  CoreResult() = default;
  CoreResult(CoreResult &&) = default;
  CoreResult &operator=(CoreResult &&) = default;
  CoreResult(const CoreResult &) = delete;
  CoreResult &operator=(const CoreResult &) = delete;
  // Borrowed outputs remain valid until the next Method execution. Owned
  // storage is used by the legacy path and float-interface controls.
  ByteView kpn, temporal;
  Bytes owned_kpn, owned_temporal;
  double method_ms = 0;
};
using ExecuteCore = std::function<CoreResult(ByteView)>;
// NSS shaders submit through the prepared ExecuTorch API; graph dispatch
// and resource lifetime remain owned by the VGF backend.
Json run_pipeline(
    const std::filesystem::path &sequence, const std::filesystem::path &shaders,
    const std::filesystem::path &output, bool benchmark = false,
    const std::string &backend = "VgfBackend", bool optimized = false,
    bool gpu_timestamps = false,
    const executorch::backends::vgf::NssBoundaryLease *boundary = nullptr);
} // namespace nx_nss
