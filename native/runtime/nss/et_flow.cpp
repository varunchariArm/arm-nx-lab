// SPDX-License-Identifier: Apache-2.0
#include "et_flow.h"
#include "pipeline.h"
#include "logging.h"
#include <executorch/extension/runner_util/inputs.h>
#include <executorch/runtime/core/evalue.h>
#include <cstdio>
#include <chrono>
namespace nx_nss {
int run(executorch::runtime::Method& method, const char* sequence,
        const char* shaders, const char* output, bool benchmark, const char* backend) {
  using namespace executorch::runtime;
  try {
    auto meta = method.method_meta();
    require(meta.num_inputs() == 1 && meta.num_outputs() == 2, "Unexpected NSS PTE interface");
    const bool integer = std::string(backend)=="VgfBackend";
    require(integer || std::string(backend)=="XnnpackBackend" || std::string(backend)=="VulkanBackend", "Unknown NSS backend");
    // Published PTEs name dimensions NHWC; fresh ET exports name them NCHW
    // with channels-last storage. Both expose the same physical INT8 bytes.
    const auto first = meta.input_tensor_meta(0);
    require(first.ok() && first->sizes().size() == 4, "Missing NSS input metadata");
    const bool logical_nhwc = integer && first->sizes()[1] == P;
    const std::vector<std::vector<int>> expected = logical_nhwc ?
      std::vector<std::vector<int>>{{1,P,W,12}, {1,P/4,W/4,36}, {1,P,W,4}} :
      std::vector<std::vector<int>>{{1,12,P,W}, {1,36,P/4,W/4}, {1,4,P,W}};
    const std::array<int,4> order = integer && !logical_nhwc ?
      std::array<int,4>{0,2,3,1} : std::array<int,4>{0,1,2,3};
    for (int i=0; i<3; ++i) {
      auto tensor = i == 0 ? meta.input_tensor_meta(0) : meta.output_tensor_meta(i-1);
      require(tensor.ok(), "Missing NSS tensor metadata");
      require(tensor->scalar_type() == (integer ? executorch::aten::ScalarType::Char : executorch::aten::ScalarType::Float) && tensor->sizes().size() == 4,
              "NSS requires INT8 channels-last or float NCHW tensors");
      for (int d=0; d<4; ++d)
        require(tensor->sizes()[d] == expected[i][d] && tensor->dim_order()[d] == order[d],
                "NSS tensor shape/layout mismatch");
    }
    benchmark_logging(benchmark);
    auto report = run_pipeline(sequence, shaders, output, [&](const Bytes& input, Bytes& kpn, Bytes& temporal) {
      std::vector<float> float_input;
      if (!integer) {
        float_input.resize(INPUT_BYTES);
        const auto* in = reinterpret_cast<const int8_t*>(input.data());
        for(size_t pixel=0;pixel<size_t(P)*W;++pixel) for(int channel=0;channel<12;++channel)
          float_input[size_t(channel)*P*W+pixel]=(int(in[pixel*12+channel])+128)*0.003912401385605335f;
      }
      std::vector<std::pair<char*, size_t>> buffers{{integer ? reinterpret_cast<char*>(const_cast<uint8_t*>(input.data())) :
          reinterpret_cast<char*>(float_input.data()), integer ? input.size() : float_input.size()*sizeof(float)}};
      auto owned = executorch::extension::prepare_input_tensors(method, {}, buffers);
      require(owned.ok(), "ExecuTorch input preparation failed");
      const auto started = std::chrono::steady_clock::now();
      const auto result = method.execute();
      const double method_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
      require(result == Error::Ok, "ExecuTorch NSS method execution failed");
      std::array<EValue, 2> values;
      require(method.get_outputs(values.data(), values.size()) == Error::Ok, "ExecuTorch output retrieval failed");
      for (int i=0; i<2; ++i) {
        require(values[i].isTensor(), "NSS output must be a tensor");
        const auto tensor = values[i].toTensor();
        const size_t bytes=i ? TEMPORAL_BYTES : KPN_BYTES;
        require(tensor.nbytes() == bytes*(integer?1:4), "NSS output byte count mismatch");
        auto& output_bytes=i ? temporal : kpn;
        if (integer) {
          const auto* begin = reinterpret_cast<const uint8_t*>(tensor.const_data_ptr<int8_t>());
          output_bytes.assign(begin, begin + tensor.nbytes());
        } else {
          output_bytes.resize(bytes);
          const auto* data=tensor.const_data_ptr<float>();
          const int channels=i?4:36;
          const size_t pixels=bytes/channels;
          for(size_t pixel=0;pixel<pixels;++pixel) for(int channel=0;channel<channels;++channel) {
            const float value=data[size_t(channel)*pixels+pixel];
            require(std::isfinite(value),"Non-finite NSS control output");
            const float q=std::nearbyint(value/0.003937007859349251f)-127.f;
            output_bytes[pixel*channels+channel]=uint8_t(int8_t(std::clamp(q,-127.f,127.f)));
          }
        }
      }
      return method_ms;
    }, benchmark, backend);
    benchmark_logging(false);
    std::puts(report.dump(2).c_str());
    return 0;
  } catch (const std::exception& e) {
    benchmark_logging(false);
    std::fprintf(stderr, "NSS pipeline failed: %s\n", e.what());
    return 1;
  }
}
} // namespace nx_nss
