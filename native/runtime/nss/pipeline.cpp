// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "vulkan.h"
#include "logging.h"
#include "../../third_party/stb/stb_image_write.h"
#include <chrono>
#include <cstdio>

namespace nx_nss {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
Json run_pipeline(const std::filesystem::path& sequence,
                  const std::filesystem::path& shaders,
                  const std::filesystem::path& output,
                  const ExecuteCore& execute, bool benchmark, const std::string& backend) {
  const auto sequence_bytes=read(sequence);
  const auto config=Json::parse(sequence_bytes);
  require(config.at("schema_version")==1 && config.at("profile")=="nss_v1_0_1_high_960x540",
          "Unsupported NSS sequence profile");
  const auto& frames=config.at("frames");
  require(frames.is_array() && !frames.empty() && frames.size()<=256, "Sequence requires 1..256 frames");
  require(frames[0].value("reset",false) || frames[0].contains("history_seed"),
          "First frame requires explicit reset or captured history seed");
  require(!std::filesystem::exists(output), "Use a new output directory");
  // Validate the entire sequence before allocating GPU resources or executing ET.
  for (const auto& frame:frames) load_frame(sequence.parent_path(),frame);
  std::filesystem::create_directories(output);
  Json report={{"status","initializing"},{"schema_version",1},{"runtime_program","ExecuTorch executor_runner"},
    {"neural_execution","ExecuTorch Method::execute -> PTE " + backend},
    {"backend",backend},
    {"processing","Android Vulkan depth scatter, fragment preprocessing and temporal reconstruction"},
    {"history","GPU ping-pong images; explicit reset zeros motion, colour and recurrent state"},
    {"buffer_interop","Host transfer boundary; independent Vulkan device and ExecuTorch/VGF device"},
    {"core_transfer_bytes_per_frame",INPUT_BYTES+KPN_BYTES+TEMPORAL_BYTES},
    {"method_interface_bytes_per_frame",(INPUT_BYTES+KPN_BYTES+TEMPORAL_BYTES)*(backend=="VgfBackend"?1:4)},
    {"benchmark",benchmark},{"event_tracer",!benchmark},{"per_call_logging",!benchmark},
    {"timing_scope",benchmark ? "Synchronous wall time including waits and host transfers. No EventTracer, GPU timestamp queries or per-call log I/O. Loading and output saving reported separately." : "Synchronous wall time with ET tracing and logging; integration timing only."},
    {"quantization_scope",backend=="VgfBackend" ? "Fixed-shape INT8 VGF; physical NHWC storage. Model origin and encoding are specified in the model manifest." : "Float NCHW PTE interface; checkpoint and neural arithmetic are specified in the model manifest. Android converts to/from the shared INT8 shader boundary."},
    {"shader_quantization_scope","Preprocess input scale corrected to 0.003912401385605335 using checkpoint metadata and exact VGF bias evidence; other published shader arithmetic preserved."},
    {"quality_validated",false},{"nx_counter_verified",false},{"frames",Json::array()}};
  const auto save_report=[&] {
    const auto serialized=report.dump(2)+"\n";
    write(output/"pipeline.json",serialized.data(),serialized.size());
  };
  save_report();
  try {
    Gpu gpu; auto init_start=Clock::now(); gpu.init();
    report["gpu"]={{"name",gpu.properties.deviceName},{"vendor_id",gpu.properties.vendorID},
                   {"device_id",gpu.properties.deviceID},{"driver_version",gpu.properties.driverVersion}};
    auto& colour=gpu.image(W,H,VK_FORMAT_B10G11R11_UFLOAT_PACK32,4);
    auto& depth=gpu.image(W,H,VK_FORMAT_R32_SFLOAT,4);
    auto& motion=gpu.image(W,H,VK_FORMAT_R16G16_SFLOAT,4);
    auto& scattered=gpu.image(W/2,H/2,VK_FORMAT_R32_UINT,4,VK_IMAGE_USAGE_STORAGE_BIT);
    auto& offset=gpu.image(W,P,VK_FORMAT_R8_UNORM,1,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    std::array<Image*,2> history, derivative, temporal;
    for (int i=0;i<2;++i) {
      history[i]=&gpu.image(OW,OH,VK_FORMAT_B10G11R11_UFLOAT_PACK32,4,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      derivative[i]=&gpu.image(W,P,VK_FORMAT_R8G8B8A8_SNORM,4,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      temporal[i]=&gpu.image(W,P,VK_FORMAT_R8G8B8A8_SNORM,4);
    }
    auto& input=gpu.buffer(INPUT_BYTES,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto& kpn=gpu.buffer(KPN_BYTES,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    const auto linear=gpu.sampler(VK_FILTER_LINEAR,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    const auto nearest=gpu.sampler(VK_FILTER_NEAREST,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    const auto transparent=gpu.sampler(VK_FILTER_LINEAR,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
    const std::array<float,4> temporal_border{-1,-1,-1,-1}, derivative_border{-1,0,0,-1};
    const auto feedback_sampler=gpu.sampler(VK_FILTER_LINEAR,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,&temporal_border);
    const auto derivative_sampler=gpu.sampler(VK_FILTER_LINEAR,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,&derivative_border);
    const auto sampled=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    auto& clear=gpu.pass({{0,0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},VK_SHADER_STAGE_COMPUTE_BIT,40);
    gpu.compute(clear,gpu.shader(shaders/"0_depth_scatter_init.comp.spv")); gpu.bind_image(clear,0,0,scattered);
    auto& scatter=gpu.pass({{0,0,sampled},{0,1,sampled},{1,0,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},VK_SHADER_STAGE_COMPUTE_BIT,40);
    gpu.compute(scatter,gpu.shader(shaders/"0_depth_scatter.comp.spv"));
    gpu.bind_image(scatter,0,0,motion,nearest); gpu.bind_image(scatter,0,1,depth,nearest); gpu.bind_image(scatter,1,0,scattered);
    auto& pre=gpu.pass({{0,0,sampled},{0,1,sampled},{0,2,sampled},{0,3,sampled},{0,4,sampled},{0,5,sampled},
                      {0,6,sampled},{1,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}},VK_SHADER_STAGE_FRAGMENT_BIT,144);
    const auto vert=gpu.shader(shaders/"fullscreen_triangle.vert.spv");
    gpu.graphics(pre,vert,gpu.shader(shaders/"1_pre_process.frag.spv"),W,P,{VK_FORMAT_R8G8B8A8_SNORM,VK_FORMAT_R8_UNORM});
    gpu.bind_image(pre,0,0,colour,linear); gpu.bind_image(pre,0,1,depth,nearest); gpu.bind_image(pre,0,2,motion,nearest);
    gpu.bind_image(pre,0,5,scattered,nearest); gpu.bind_buffer(pre,1,0,input);
    auto& post=gpu.pass({{0,0,sampled},{0,1,sampled},{0,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                        {0,3,sampled},{0,4,sampled},{0,5,sampled}},VK_SHADER_STAGE_FRAGMENT_BIT,120);
    gpu.graphics(post,vert,gpu.shader(shaders/"3_post_process.frag.spv"),OW,OH,{VK_FORMAT_B10G11R11_UFLOAT_PACK32});
    gpu.bind_image(post,0,0,colour,linear); gpu.bind_buffer(post,0,2,kpn);
    gpu.bind_image(post,0,4,motion,nearest); gpu.bind_image(post,0,5,offset,nearest);
    std::array<VkFramebuffer,2> pre_target, post_target;
    for (int i=0;i<2;++i) {
      pre_target[i]=gpu.framebuffer(pre,{derivative[i]->view,offset.view});
      post_target[i]=gpu.framebuffer(post,{history[i]->view});
    }
    report["initialization_ms"]=elapsed(init_start);
    int previous=0;
    HistoryState state;
    for(size_t index=0;index<frames.size();++index) {
      const auto frame_start=Clock::now();
      auto frame=load_frame(sequence.parent_path(),frames[index]);
      const auto load_ms=elapsed(frame_start); const auto processing_start=Clock::now();
      const auto setup_start=Clock::now();
      state.prepare(frame);
      if(frame.reset) {
        gpu.clear(*history[previous],{0,0,0,0});
        gpu.clear(*temporal[previous],temporal_border); gpu.clear(*derivative[previous],derivative_border);
      } else if(frame.seed) {
        gpu.upload(*history[previous],frame.seed_colour);
        gpu.upload(*temporal[previous],frame.seed_temporal); gpu.upload(*derivative[previous],frame.seed_derivative);
      }
      gpu.upload(colour,frame.colour); gpu.upload(depth,frame.depth); gpu.upload(motion,frame.motion);
      const int next=1-previous;
      gpu.bind_image(pre,0,3,*history[previous],linear);
      gpu.bind_image(pre,0,4,*temporal[previous],feedback_sampler);
      gpu.bind_image(pre,0,6,*derivative[previous],derivative_sampler);
      const auto upload_ms=elapsed(setup_start); const auto pre_start=Clock::now();
      gpu.begin(); gpu.dispatch(clear,frame.scatter_push); gpu.dispatch(scatter,frame.scatter_push);
      gpu.dispatch(pre,frame.pre_push,pre_target[next]); gpu.host_read(); gpu.submit();
      const auto pre_ms=elapsed(pre_start); const auto input_start=Clock::now();
      gpu.invalidate(input);
      const auto* ptr=static_cast<const uint8_t*>(input.mapped);
      Bytes core_input(ptr,ptr+INPUT_BYTES), core_kpn, core_temporal;
      const auto input_readback_ms=elapsed(input_start); const auto core_start=Clock::now();
      const auto calls_before=delegate_calls();
      const double method_ms=execute(core_input,core_kpn,core_temporal);
      require(delegate_calls()==calls_before+(backend=="VgfBackend"?1:0),"Unexpected VGF delegate execution count");
      require(core_kpn.size()==KPN_BYTES && core_temporal.size()==TEMPORAL_BYTES,"Neural callback violated NSS output contract");
      const auto et_ms=elapsed(core_start); const auto output_start=Clock::now();
      std::memcpy(kpn.mapped,core_kpn.data(),KPN_BYTES); gpu.flush(kpn);
      gpu.upload(*temporal[next],core_temporal);
      gpu.bind_image(post,0,1,*history[previous],linear);
      gpu.bind_image(post,0,3,*temporal[next],transparent);
      const auto output_upload_ms=elapsed(output_start); const auto post_start=Clock::now();
      gpu.begin(); gpu.dispatch(post,frame.post_push,post_target[next]); gpu.submit();
      const auto post_ms=elapsed(post_start);
      previous=next;
      state.commit(frame);
      const auto processing_ms=elapsed(processing_start); const auto save_start=Clock::now();
      Json row={{"frame",index},{"reset",frame.reset},{"captured_history_seed",frame.seed},
        {"load_ms",load_ms},{"upload_and_history_ms",upload_ms},{"preprocess_ms",pre_ms},
        {"input_readback_ms",input_readback_ms},{"executorch_call_ms",et_ms},{"executorch_method_ms",method_ms},
        {"output_upload_ms",output_upload_ms},{"postprocess_ms",post_ms},{"processing_ms",processing_ms}};
      if(frame.save || frame.save_linear) {
        char prefix[32]; std::snprintf(prefix,sizeof(prefix),"frame-%03zu",index);
        const auto packed=gpu.download(*history[previous]);
        write(output/(std::string(prefix)+"-linear-r11g11b10.bin"),packed.data(),packed.size());
        if(frame.save) {
        const auto rgb=display_rgb(packed,load<float>(frame.pre_push,128));
        auto output_png=output/(std::string(prefix)+"-nss.png");
        require(stbi_write_png(output_png.c_str(),OW,OH,3,rgb.data(),OW*3),"Failed to write NSS PNG");
        const auto original=display_rgb(frame.colour,load<float>(frame.pre_push,128));
        auto input_png=output/(std::string(prefix)+"-input.png");
        require(stbi_write_png(input_png.c_str(),W,H,3,original.data(),W*3),"Failed to write input PNG");
        // Raw scene-linear packed output preserves values for later numerical
        // qualification. Never evaluate model fidelity on tone-mapped PNG alone.
        write(output/(std::string(prefix)+"-input.i8"),core_input.data(),core_input.size());
        write(output/(std::string(prefix)+"-kpn.i8"),core_kpn.data(),core_kpn.size());
        write(output/(std::string(prefix)+"-temporal.i8"),core_temporal.data(),core_temporal.size());
        row["output_png"]=output_png.filename().string(); row["input_png"]=input_png.filename().string();
        }
      }
      row["save_ms"]=elapsed(save_start); row["total_frame_ms"]=elapsed(frame_start);
      report["frames"].push_back(row); report["status"]="running"; save_report();
      if (!benchmark) std::fprintf(stderr,"NSS frame %zu: pre %.3f, ET %.3f, post %.3f, processing %.3f ms\n",index,pre_ms,et_ms,post_ms,processing_ms);
    }
    report["vgf_delegate_calls"]=delegate_calls();
    report["executorch_method_calls"]=frames.size();
    report["status"]="executed_quality_unvalidated"; save_report(); return report;
  } catch(const std::exception& e) {
    report["status"]="failed"; report["error"]=e.what(); save_report(); throw;
  }
}
} // namespace nx_nss
