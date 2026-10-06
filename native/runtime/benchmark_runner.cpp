// SPDX-License-Identifier: Apache-2.0
// End-to-end native ExecuTorch timing with no EventTracer and no per-call I/O.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#ifdef NX_GPU_COUNTERS
#include <hwcpipe/gpu.hpp>
#include <hwcpipe/sampler.hpp>
#include <unistd.h>
#endif

static size_t vgf_calls = 0;
void et_pal_emit_log_message(et_timestamp_t, et_pal_log_level_t level,
    const char* file, const char*, size_t line, const char* msg, size_t length) {
  // Count the backend's actual execution entries without doing timed log I/O.
  if (std::strstr(file, "VGFBackend") && std::strstr(msg, "VGF execute:")) ++vgf_calls;
  if (level == kError || level == kFatal)
    std::fprintf(stderr, "%c %s:%zu %.*s\n", (char)level, file, line, (int)length, msg);
}

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b-a).count();
}
int main(int argc, char** argv) {
  if (argc != 7) {
    std::fprintf(stderr, "Usage: nx_benchmark_runner model.pte input.f32 output.f32 warmups repeats cpu_threads\n");
    return 2;
  }
  const int warmups = std::atoi(argv[4]), repeats = std::atoi(argv[5]), threads = std::atoi(argv[6]);
  if (warmups < 0 || warmups > 100 || repeats < 1 || repeats > 10000 || threads < 1 || threads > 32) return 2;
  unsetenv("EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES");
  unsetenv("EXECUTORCH_VGF_ENABLE_NEURAL_STATISTICS");
  executorch::runtime::runtime_init();
  executorch::extension::threadpool::get_threadpool()->_unsafe_reset_threadpool(threads);
  auto start = Clock::now();
  executorch::extension::Module module(argv[1]); // EventTracer defaults to nullptr.
  if (module.load_forward() != executorch::runtime::Error::Ok) return 3;
  double load_ms = ms(start, Clock::now());
  auto meta = module.method_meta("forward");
  if (!meta.ok() || meta->num_inputs() != 1) return 4;
  auto input_meta = meta->input_tensor_meta(0);
  if (!input_meta.ok() || input_meta->scalar_type() != executorch::aten::ScalarType::Float) return 4;
  std::vector<executorch::aten::SizesType> sizes(input_meta->sizes().begin(), input_meta->sizes().end());
  size_t count=1;
  for (auto s: sizes) count *= s;
  std::vector<float> input(count);
  std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != (std::streamoff)(count*sizeof(float))) return 5;
  in.seekg(0); in.read(reinterpret_cast<char*>(input.data()), count*sizeof(float));
  if (!in) return 5;
  auto tensor = executorch::extension::make_tensor_ptr(sizes, input.data());
  std::vector<executorch::runtime::EValue> inputs{*tensor};
  std::vector<double> samples; samples.reserve(1+warmups+repeats);
  std::vector<executorch::runtime::EValue> outputs;
#ifdef NX_GPU_COUNTERS
  auto gpu = hwcpipe::gpu(0);
  if (!gpu) { std::fprintf(stderr,"GPU counters: unable to open Mali device\n"); return 9; }
  auto config = hwcpipe::sampler_config(gpu);
  const hwcpipe_counter counters[] = {MaliNeuralQueueTask, MaliNeuralQueueJob, MaliNeuralQueueActiveCy};
  const char* names[] = {"neural_queue_tasks", "neural_queue_jobs", "neural_queue_active_cycles"};
  for (auto c : counters) {
    auto ec=config.add_counter(c);
    if(ec) { std::fprintf(stderr,"GPU counter unavailable: %s\n",ec.message().c_str()); return 9; }
  }
  hwcpipe::sampler<> sampler(config);
  auto ec=sampler.start_sampling();
  if(ec) { std::fprintf(stderr,"GPU sampling failed: %s\n",ec.message().c_str()); return 9; }
  auto print_counters=[&](const char* phase) {
    auto error=sampler.sample_now();
    if(error) { std::fprintf(stderr,"GPU sample failed: %s\n",error.message().c_str()); return; }
    std::fprintf(stderr,"GPU_COUNTERS %s",phase);
    for(size_t c=0;c<3;++c) {
      hwcpipe::counter_sample s;
      auto err=sampler.get_counter_value(counters[c],s);
      if(!err) std::fprintf(stderr," %s=%.0f",names[c],s.type==hwcpipe::counter_sample::type::uint64?(double)s.value.uint64:s.value.float64);
    }
    std::fprintf(stderr,"\n");
  };
  usleep(500000); print_counters("idle_500ms_before");
#endif
  for (int i=0; i<1+warmups+repeats; ++i) {
    auto begin = Clock::now();
    auto result = module.forward(inputs);
    auto end = Clock::now();
    if (!result.ok()) return 6;
    samples.push_back(ms(begin,end));
    outputs = std::move(result.get());
  }
#ifdef NX_GPU_COUNTERS
  print_counters("workload");
  usleep(500000); print_counters("idle_500ms_after");
  sampler.stop_sampling();
#endif
  if (outputs.size()!=1 || !outputs[0].isTensor()) return 7;
  auto output = outputs[0].toTensor();
  if (output.scalar_type()!=executorch::aten::ScalarType::Float) return 7;
  std::ofstream out(argv[3],std::ios::binary);
  out.write(reinterpret_cast<const char*>(output.const_data_ptr<float>()),output.nbytes());
  if (!out) return 8;
  std::printf("{\"executorch_version\":\"1.5.1\",\"etdump_enabled\":false,\"timestamp_queries\":false,\"load_ms\":%.9f,\"vgf_delegate_calls\":%zu,\"all_iteration_ms\":[",load_ms,vgf_calls);
  for(size_t i=0;i<samples.size();++i) std::printf("%s%.9f",i?",":"",samples[i]);
  std::printf("]}\n");
  return 0;
}
