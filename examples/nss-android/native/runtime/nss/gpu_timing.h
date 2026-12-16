#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace nx_nss {
// A host completion bound shorter than the counter period excludes extra wraps.
inline double timestamp_duration_ms(uint64_t start, uint64_t end,
                                    uint32_t valid_bits, double period_ns,
                                    double completion_bound_ms) {
  if (valid_bits == 0 || valid_bits > 64 || !std::isfinite(period_ns) || period_ns <= 0 ||
      !std::isfinite(completion_bound_ms) || completion_bound_ms <= 0)
    throw std::runtime_error("Invalid Vulkan timestamp calibration/completion bound");
  const long double wrap_ns = std::ldexp(static_cast<long double>(period_ns), valid_bits);
  if (completion_bound_ms * 1e6L >= wrap_ns)
    throw std::runtime_error("Vulkan timestamp interval may span multiple counter wraps");
  const uint64_t mask = valid_bits == 64 ? std::numeric_limits<uint64_t>::max() : (uint64_t{1} << valid_bits) - 1;
  const auto ticks = (end - start) & mask;
  const double duration_ms=static_cast<double>(ticks) * period_ns / 1e6;
  if (!std::isfinite(duration_ms) || duration_ms > completion_bound_ms + 2*period_ns/1e6)
    throw std::runtime_error("GPU timestamp duration exceeds enclosing completion interval");
  return duration_ms;
}
} // namespace nx_nss
