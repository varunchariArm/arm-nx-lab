// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace nx_nss {
using Json = nlohmann::json;
using Bytes = std::vector<uint8_t>;
constexpr int W = 960, H = 540, P = 544, OW = 1920, OH = 1080;
constexpr size_t INPUT_BYTES = size_t(W) * P * 12;
constexpr size_t KPN_BYTES = size_t(W / 4) * (P / 4) * 36;
constexpr size_t TEMPORAL_BYTES = size_t(W) * P * 4;
// Literal error messages need no allocation on the successful per-element path.
inline void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
inline void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
inline Bytes read(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  require(bool(f), "Cannot read " + path.string());
  auto n = f.tellg();
  require(n >= 0 && n <= 128 * 1024 * 1024, "Input exceeds 128 MiB limit");
  Bytes bytes(static_cast<size_t>(n));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  require(bool(f), "Incomplete read: " + path.string());
  return bytes;
}
inline void write(const std::filesystem::path& path, const void* p, size_t n) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(p), n);
  require(bool(f), "Cannot write " + path.string());
}
inline std::filesystem::path asset(const std::filesystem::path& root, const std::string& name) {
  const std::filesystem::path relative(name);
  require(!relative.empty() && !relative.is_absolute(), "Asset path must be relative");
  for (const auto& part : relative) require(part != "..", "Asset path escapes bundle");
  const auto base = std::filesystem::canonical(root);
  const auto result = std::filesystem::canonical(base / relative);
  const auto inside = result.lexically_relative(base);
  require(!inside.empty() && *inside.begin() != "..", "Asset symlink escapes bundle");
  return result;
}
template<class T> inline T load(const Bytes& b, size_t offset) {
  require(offset + sizeof(T) <= b.size(), "Truncated binary metadata");
  T value; std::memcpy(&value, b.data() + offset, sizeof(T)); return value;
}
template<class T> inline void store(Bytes& b, size_t offset, T value) {
  require(offset + sizeof(T) <= b.size(), "Invalid metadata offset");
  std::memcpy(b.data() + offset, &value, sizeof(T));
}
// Public assets use uncompressed, single-mip DX10 DDS. Preserve their texel
// bytes; Vulkan performs the packed-float/SNORM sampling on the device.
inline Bytes dds(const std::filesystem::path& path, uint32_t w, uint32_t h,
                 uint32_t dxgi, size_t bytes_per_pixel) {
  auto b = read(path);
  require(b.size() >= 148 && std::memcmp(b.data(), "DDS ", 4) == 0,
          "Expected DX10 DDS: " + path.string());
  require(load<uint32_t>(b, 4) == 124 && load<uint32_t>(b, 76) == 32 &&
          load<uint32_t>(b, 12) == h && load<uint32_t>(b, 16) == w &&
          load<uint32_t>(b, 28) <= 1 && load<uint32_t>(b, 84) == 0x30315844 &&
          load<uint32_t>(b, 128) == dxgi && load<uint32_t>(b, 132) == 3 &&
          load<uint32_t>(b, 136) == 0 && load<uint32_t>(b, 140) == 1 &&
          b.size() == 148 + size_t(w) * h * bytes_per_pixel,
          "DDS format/extent/mip/array mismatch: " + path.string());
  return Bytes(b.begin() + 148, b.end());
}
inline Bytes push_npy(const std::filesystem::path& path, size_t expected) {
  auto b = read(path);
  require(b.size() >= 10 && std::memcmp(b.data(), "\x93NUMPY", 6) == 0 && b[7] == 0,
          "Invalid push-constant NPY");
  require(b[6] == 1 || b[6] == 2, "Unsupported NPY version");
  size_t start = b[6] == 1 ? 10 : 12;
  size_t count = b[6] == 1 ? load<uint16_t>(b, 8) : load<uint32_t>(b, 8);
  require(start + count <= b.size(), "Truncated NPY header");
  std::string header(b.begin() + start, b.begin() + start + count);
  require(header.find("'descr': '|i1'") != std::string::npos &&
          header.find("'fortran_order': False") != std::string::npos &&
          header.find("'shape': (" + std::to_string(expected) + ",)") != std::string::npos &&
          b.size() == start + count + expected, "NPY push-constant contract mismatch");
  return Bytes(b.begin() + start + count, b.end());
}
struct Frame {
  Bytes colour, depth, motion, scatter_push, pre_push, post_push;
  Bytes seed_colour, seed_temporal, seed_derivative;
  bool reset = false, seed = false, save = true, save_linear = false;
};
inline Bytes read_slice(const std::filesystem::path& path, uint64_t offset, size_t bytes) {
  std::ifstream f(path,std::ios::binary|std::ios::ate);
  require(bool(f),"Cannot open raw capture");
  const auto length=f.tellg();
  require(length>=0 && offset<=uint64_t(length) && bytes<=uint64_t(length)-offset,
          "Raw capture slice outside file");
  Bytes b(bytes);f.seekg(offset);f.read(reinterpret_cast<char*>(b.data()),bytes);
  require(bool(f),"Truncated raw capture slice");return b;
}
inline uint32_t half_to_ufloat(uint16_t bits,unsigned mantissa) {
  require((bits&0x7c00)!=0x7c00 && (!(bits&0x8000) || (bits&0x7fff)==0),"Invalid captured HDR colour");
  bits &= 0x7fff;
  const unsigned shift=10-mantissa;
  // Shared exponent bias: reduce FP16 mantissa with round-to-nearest-even.
  const uint32_t rounded=(uint32_t(bits)+((1u<<(shift-1))-1)+((bits>>shift)&1))>>shift;
  return std::min(rounded,(31u<<mantissa)-1);
}
inline Frame load_raw_frame(const std::filesystem::path& root,const Json& frame) {
  constexpr size_t pixels=size_t(W)*H, colour_bytes=pixels*3*2, depth_bytes=pixels*4, motion_bytes=pixels*2*2;
  auto raw=read_slice(asset(root,frame.at("capture").get<std::string>()),frame.at("offset").get<uint64_t>(),
                      colour_bytes+depth_bytes+motion_bytes);
  Frame f;f.colour.resize(pixels*4);f.motion.resize(motion_bytes);
  f.depth=Bytes(raw.begin()+colour_bytes,raw.begin()+colour_bytes+depth_bytes);
  for(size_t pixel=0;pixel<pixels;++pixel) {
    uint32_t packed=half_to_ufloat(load<uint16_t>(raw,pixel*2),6) |
      (half_to_ufloat(load<uint16_t>(raw,(pixels+pixel)*2),6)<<11) |
      (half_to_ufloat(load<uint16_t>(raw,(2*pixels+pixel)*2),5)<<22);
    store<uint32_t>(f.colour,pixel*4,packed);
    // Dataset channels are (row,column); Vulkan RG motion is (x,y).
    const size_t base=colour_bytes+depth_bytes;
    store<uint16_t>(f.motion,pixel*4,load<uint16_t>(raw,base+(pixels+pixel)*2));
    store<uint16_t>(f.motion,pixel*4+2,load<uint16_t>(raw,base+pixel*2));
  }
  const auto& metadata=frame.at("metadata");
  require(metadata.at("render_size_yx")==Json::array({H,W}),"Captured render dimensions mismatch");
  const auto depth=metadata.at("depth_params").get<std::array<float,4>>();
  const auto jitter=metadata.at("jitter_yx").get<std::array<float,2>>();
  for(float v:depth) require(std::isfinite(v),"Invalid captured depth parameters");
  const float exposure=std::exp(frame.value("exposure_override_log",metadata.at("exposure_log").get<float>()));
  require(std::isfinite(exposure)&&exposure>0,"Invalid captured exposure");
  f.scatter_push.resize(40);f.pre_push.resize(144);f.post_push.resize(120);
  auto f2=[](Bytes& b,int off,float x,float y){store<float>(b,off,x);store<float>(b,off+4,y);};
  auto i2=[](Bytes& b,int off,int x,int y){store<int>(b,off,x);store<int>(b,off+4,y);};
  f2(f.scatter_push,0,2,2);f2(f.scatter_push,8,.5f,.5f);i2(f.scatter_push,16,W/2,H/2);
  f2(f.scatter_push,24,W,H);f2(f.scatter_push,32,2.f/W,2.f/H);
  for(int i=0;i<4;++i)store<float>(f.pre_push,i*4,depth[i]);
  f2(f.pre_push,16,jitter[1],jitter[0]);f2(f.pre_push,24,jitter[1]/W,jitter[0]/H);
  f2(f.pre_push,48,1,1);f2(f.pre_push,56,1,1);i2(f.pre_push,64,W,H);i2(f.pre_push,72,W,H);i2(f.pre_push,80,W,P);
  f2(f.pre_push,88,1.f/W,1.f/H);f2(f.pre_push,96,1.f/W,1.f/H);f2(f.pre_push,104,1.f/W,1.f/P);
  f2(f.pre_push,112,2.f/W,2.f/H);f2(f.pre_push,120,W,H);f2(f.pre_push,128,exposure,1.f/exposure);
  store<float>(f.pre_push,136,1.37e-5f*std::sqrt(1+depth[2]*depth[2]+depth[3]*depth[3])*std::hypot(float(W),float(H)));
  store<float>(f.pre_push,140,1+2*std::min(1.f,std::hypot(float(W),float(H))/std::hypot(1920.f,1080.f)));
  f2(f.post_push,0,2,2);f2(f.post_push,8,.5f,.5f);i2(f.post_push,16,OW,OH);i2(f.post_push,24,W,H);
  i2(f.post_push,32,W/4,P/4);f2(f.post_push,40,1.f/OW,1.f/OH);f2(f.post_push,48,1.f/W,1.f/H);
  f2(f.post_push,56,4.f/W,4.f/P);f2(f.post_push,64,1.f,float(H)/P);f2(f.post_push,72,.25f,.25f);
  i2(f.post_push,80,2,2);f2(f.post_push,88,exposure,1.f/exposure);
  i2(f.post_push,104,(int(std::floor((jitter[1]+.5f)*2))-1+2)%2,(int(std::floor((jitter[0]+.5f)*2))-1+2)%2);
  i2(f.post_push,112,W,H);return f;
}
inline Frame load_frame(const std::filesystem::path& root, const Json& frame) {
  Frame f;
  const auto format=frame.value("source_format",std::string("dds"));
  require(format=="dds" || format=="safetensors_chw_raw","Unknown captured frame format");
  if(format=="safetensors_chw_raw") f=load_raw_frame(root,frame);
  f.reset = frame.value("reset", false); f.seed = frame.contains("history_seed");
  f.save = frame.value("save", true);
  f.save_linear = frame.value("save_linear",false);
  require(!(f.reset && f.seed), "Choose reset or history seed, not both");
  auto file = [&](const char* key) { return asset(root, frame.at(key).get<std::string>()); };
  if(format=="dds") {
  f.colour = dds(file("colour"), W, H, 26, 4);
  f.depth = dds(file("depth"), W, H, 41, 4);
  f.motion = dds(file("motion"), W, H, 34, 4);
  f.scatter_push = push_npy(file("scatter_push"), 40);
  f.pre_push = push_npy(file("pre_push"), 144);
  f.post_push = push_npy(file("post_push"), 120);
  }
  auto dims = [](const Bytes& b, int offset, int w, int h) {
    require(load<int>(b, offset) == w && load<int>(b, offset + 4) == h,
            "Push constants do not match fixed High 960x540 graph");
  };
  dims(f.scatter_push, 16, W/2, H/2);
  dims(f.pre_push, 64, W, H); dims(f.pre_push, 72, W, H); dims(f.pre_push, 80, W, P);
  dims(f.post_push, 16, OW, OH); dims(f.post_push, 24, W, H);
  dims(f.post_push, 32, W/4, P/4); dims(f.post_push, 80, 2, 2); dims(f.post_push, 112, W, H);
  const float exposure = load<float>(f.pre_push, 128);
  require(std::isfinite(exposure) && exposure > 0 &&
          load<float>(f.post_push, 88) == exposure &&
          std::abs(load<float>(f.pre_push, 132) * exposure - 1) < 1e-5 &&
          load<float>(f.post_push, 92) == load<float>(f.pre_push, 132), "Invalid exposure metadata");
  for (int offset : {16, 20}) {
    float jitter = load<float>(f.pre_push, offset);
    require(std::isfinite(jitter) && jitter >= -.5f && jitter < .5f,
            "Static 2x shader requires jitter in [-0.5, 0.5)");
  }
  if (f.seed) {
    auto source = [&](const char* key) { return asset(root, frame.at("history_seed").at(key).get<std::string>()); };
    f.seed_colour = dds(source("colour"), OW, OH, 26, 4);
    f.seed_temporal = dds(source("temporal"), W, P, 31, 4);
    f.seed_derivative = dds(source("derivative"), W, P, 31, 4);
  }
  return f;
}
struct HistoryState {
  bool valid = false;
  std::array<float,4> jitter{};
  void prepare(Frame& frame) {
    require(valid || frame.seed || frame.reset, "First frame needs history seed or reset");
    require(!(frame.seed && frame.reset), "Conflicting history initialization");
    if(frame.reset) {
      jitter.fill(0); std::fill(frame.motion.begin(),frame.motion.end(),0);
    } else if(frame.seed) {
      for(int d=0;d<4;++d) jitter[d]=load<float>(frame.pre_push,32+d*4);
    }
    for(int d=0;d<4;++d) store<float>(frame.pre_push,32+d*4,jitter[d]);
    store<float>(frame.post_push,96,frame.reset?0.f:1.f);
  }
  // Call only after successful reconstruction; failed inference cannot advance
  // the temporal state to a frame that has not been produced.
  void commit(const Frame& frame) {
    for(int d=0;d<4;++d) jitter[d]=load<float>(frame.pre_push,16+d*4);
    valid=true;
  }
};
// R11G11B10 unsigned-float storage -> scene-linear RGB, followed by exposure,
// Reinhard tone mapping and sRGB encoding for a viewable PNG. History stays
// scene-linear on the GPU; this conversion is outside reconstruction timing.
inline float unpack_ufloat(uint32_t bits, unsigned mantissa) {
  const auto exponent = bits >> mantissa;
  const auto fraction = bits & ((1u << mantissa) - 1);
  require(exponent != 31, "Non-finite reconstructed HDR pixel");
  return exponent ? std::ldexp(1.f + float(fraction) / (1u << mantissa), int(exponent) - 15)
                  : std::ldexp(float(fraction), -14 - int(mantissa));
}
inline std::vector<uint8_t> display_rgb(const Bytes& packed, float exposure) {
  require(packed.size() % 4 == 0 && std::isfinite(exposure) && exposure > 0, "Invalid HDR image");
  std::vector<uint8_t> rgb(packed.size()/4*3);
  for (size_t i = 0; i < packed.size()/4; ++i) {
    uint32_t pixel = load<uint32_t>(packed, i*4);
    float c[3] = {unpack_ufloat(pixel & 2047, 6), unpack_ufloat((pixel >> 11) & 2047, 6),
                  unpack_ufloat(pixel >> 22, 5)};
    for (int k=0; k<3; ++k) {
      double e = double(c[k]) * exposure, mapped = e / (1 + e);
      double srgb = mapped <= .0031308 ? 12.92 * mapped : 1.055 * std::pow(mapped, 1./2.4) - .055;
      rgb[i*3+k] = uint8_t(std::nearbyint(std::clamp(srgb, 0., 1.)*255));
    }
  }
  return rgb;
}
} // namespace nx_nss
