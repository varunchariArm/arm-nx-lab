#include "pipeline.h"
#include "vulkan.h"
#include "logging.h"
#include "stb_image_write.h"
#include <chrono>
#include <cstdio>
#include <optional>
#include <thread>
#include "trace.h"

namespace nx_nss {
void record_delegate_call();
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
Json run_pipeline(const std::filesystem::path& sequence,
                  const std::filesystem::path& shaders,
                  const std::filesystem::path& output,
                  bool benchmark, const std::string& backend, bool optimized, bool gpu_timestamps, const executorch::backends::vgf::NssBoundaryLease* boundary) {
  const double duration=std::getenv("NX_SUSTAIN_SECONDS") ? std::stod(std::getenv("NX_SUSTAIN_SECONDS")) : 0;
  const double fps=std::getenv("NX_SUSTAIN_FPS") ? std::stod(std::getenv("NX_SUSTAIN_FPS")) : 0;
  require(duration>=0 && duration<=300 && fps>=0 && fps<=120,"Invalid sustained configuration");
  Trace trace;
  require(!boundary || optimized, "Shared boundary requires optimized submissions");
  const char* stream_env=std::getenv("NX_VGF_COMMAND_STREAM");
  const bool command_stream=stream_env && std::strcmp(stream_env,"1")==0;
  require(!gpu_timestamps || command_stream,
          "Whole-frame GPU diagnostics require combined or deferred mode");
  const auto enabled=[](const char* key){const char* value=std::getenv(key);return value && std::strcmp(value,"1")==0;};
  const bool resident_inputs=enabled("NX_NSS_RESIDENT_INPUTS");
  const bool temporal_alias=enabled("NX_NSS_TEMPORAL_ALIAS");
  const bool defer_report=enabled("NX_NSS_DEFER_REPORT");
  const bool stage_queries=enabled("NX_SUSTAIN_STAGE_QUERIES");
  require(!stage_queries || gpu_timestamps,"Stage diagnostics require GPU queries");
  require(!temporal_alias || command_stream,"Temporal alias requires command stream");
  require(!command_stream || boundary, "Command stream requires shared boundaries");
#ifndef NX_NSS_COMMAND_STREAM
  require(!command_stream, "Command stream is not built into this runtime");
#endif
  const auto sequence_bytes=read(sequence);
  const auto config=Json::parse(sequence_bytes);
  require(config.at("schema_version")==1 && config.at("profile")=="nss_v1_0_1_high_960x540",
          "Unsupported NSS sequence profile");
  const auto& frames=config.at("frames");
  require(frames.is_array() && !frames.empty() && frames.size()<=256, "Sequence requires 1..256 frames");
  require(!resident_inputs || frames.size()<=100,"Resident capture is limited to 100 frames (593 MiB input pixels)");
  require(frames[0].value("reset",false) || frames[0].contains("history_seed"),
          "First frame requires explicit reset or captured history seed");
  require(!std::filesystem::exists(output), "Use a new output directory");
  // Validate the entire sequence before allocating GPU resources or executing ET.
  for (const auto& frame:frames) load_frame(sequence.parent_path(),frame);
  std::filesystem::create_directories(output);
  Json report={{"status","initializing"},{"schema_version",1},{"runtime_program","ExecuTorch executor_runner"},
    {"io_mode",optimized ? "borrowed_host_batched" : "legacy_copy"},
    {"gpu_zero_copy",false},{"gpu_timestamps",gpu_timestamps},
    {"gpu_timing_scope","Optional whole GPU frame timestamps span pre-processing, VGF and post-processing in one submission. Diagnostic runs are separate from headline wall timings; no graph-only interval is reported."},
    {"stage_timing_scope",optimized ? "Uploads measure host staging/command recording; their GPU execution and wait are included in pre/postprocessing. Compare processing totals across modes." : "Uploads and pre/postprocessing each include their own GPU completion wait."},
    {"neural_execution","ExecuTorch Method::execute -> PTE " + backend},
    {"backend",backend},
    {"processing","Android Vulkan depth scatter, fragment preprocessing and temporal reconstruction"},
    {"history","GPU ping-pong images; explicit reset zeros motion, colour and recurrent state"},
    {"buffer_interop","Host transfer boundary; independent Vulkan device and ExecuTorch/VGF device"},
    {"core_transfer_bytes_per_frame",INPUT_BYTES+KPN_BYTES+TEMPORAL_BYTES},
    {"method_interface_bytes_per_frame",(INPUT_BYTES+KPN_BYTES+TEMPORAL_BYTES)*(backend=="VgfBackend"?1:4)},
    {"benchmark",benchmark},{"event_tracer",!benchmark},{"per_call_logging",!benchmark},
    {"timing_scope","Complete processing wall time including frame setup, recording, execution and successful completion. Loading, saving and pacing sleeps excluded. GPU timestamp and system-trace diagnostics are opt-in and reported separately."},
    {"quantization_scope",backend=="VgfBackend" ? "Fixed-shape INT8 VGF; physical NHWC storage. Model origin and encoding are specified in the model manifest." : "Float NCHW PTE interface; checkpoint and neural arithmetic are specified in the model manifest. Android converts to/from the shared INT8 shader boundary."},
    {"shader_quantization_scope","Preprocess input scale corrected to 0.003912401385605335 using checkpoint metadata and exact VGF bias evidence; other published shader arithmetic preserved."},
    {"quality_validated",false},{"nx_counter_verified",false},{"frames",Json::array()}};
  const auto save_report=[&] {
    const auto serialized=report.dump(2)+"\n";
    write(output/"pipeline.json",serialized.data(),serialized.size());
  };
  save_report();
  try {
    auto gpu_owner = std::make_shared<Gpu>();
    auto& gpu = *gpu_owner;
    require(boundary && boundary->execution, "Prepared boundary required");
    gpu.execution = boundary->execution;
    gpu.boundary_owners = boundary->buffers;
    gpu.optimized_coherency=optimized; gpu.gpu_timestamps=gpu_timestamps;gpu.whole_frame_queries=!stage_queries;
    report["stage_gpu_diagnostics"]=stage_queries;
    if(stage_queries)report["gpu_timing_scope"]="Diagnostic serialized stage intervals. vgf_and_boundary spans the producer tail through the consumer head, including VGF and boundary synchronization; it is not an isolated neural-engine timer. Extra barriers perturb scheduling. Excluded from headline timings.";
    const bool deferred = enabled("NX_NSS_DEFER_COMPLETION");
    auto init_start=Clock::now(); gpu.init();
    const auto context_init_ms=elapsed(init_start);
    report["context_sharing"] = {{"active", gpu.shared_context_active},
        {"resource_sharing", bool(boundary)}, {"host_copies_retained", !boundary}};
    report["boundary_zero_cpu_copy"] = bool(boundary);
    report["boundary_host_copy_bytes_per_frame"] = boundary ? 0 : INPUT_BYTES + 2*(KPN_BYTES+TEMPORAL_BYTES);
    report["temporal_gpu_copy_bytes_per_frame"] = temporal_alias ? 0 : TEMPORAL_BYTES;
    report["temporal_image_alias"] = temporal_alias;
    report["resident_inputs"] = resident_inputs;
    report["per_frame_report_write"] = !defer_report;
    report["input_upload_bytes_per_frame"] = resident_inputs ? 0 : size_t(W)*H*12;
    report["command_stream"] = command_stream;
    report["prepared_async_api"] = true;
    report["completion_deferred"] = deferred;
    report["neural_execution"]="Owned prepared ExecuTorch VGF execution; normal Method stepping bypassed after direct-static eligibility validation";
    report["prepared_execution_scope"] = command_stream ?
        "Prepared enqueue plus completion wait covers pre + VGF + post; one queue submission." :
        "Prepared graph enqueue plus completion wait; app pre/post complete separately.";
    if (boundary) {
      report["io_mode"] = "delegate_owned_shared_boundary";
      report["core_transfer_bytes_per_frame"] = 0;
      report["buffer_interop"] = "Delegate-owned linear tensor/buffer aliases; external ET input/outputs. Temporal GPU buffer-to-image copy retained; all three submissions wait.";
    }
    if (command_stream) {
      report["buffer_interop"]="Shared delegate buffers; one submission of pre/VGF/post command buffers and one VGF fence wait. Temporal GPU copy retained.";
      report["stage_timing_scope"]="Pre/post intervals are CPU recording time. ET method includes the entire GPU frame submission and completion. Compare processing and graph GPU intervals, not ET method across modes.";
    }
    report["gpu"]={{"name",gpu.properties.deviceName},{"vendor_id",gpu.properties.vendorID},
                   {"device_id",gpu.properties.deviceID},{"driver_version",gpu.properties.driverVersion},
                   {"api_version",gpu.properties.apiVersion},{"queue_family",gpu.family},
                   {"timestamp_valid_bits",gpu.timestamp_valid_bits},
                   {"timestamp_period_ns",std::isfinite(gpu.properties.limits.timestampPeriod) ? Json(gpu.properties.limits.timestampPeriod) : Json(nullptr)}};
    auto& colour=gpu.image(W,H,VK_FORMAT_B10G11R11_UFLOAT_PACK32,4);
    auto& depth=gpu.image(W,H,VK_FORMAT_R32_SFLOAT,4);
    auto& motion=gpu.image(W,H,VK_FORMAT_R16G16_SFLOAT,4);
    auto& scattered=gpu.image(W/2,H/2,VK_FORMAT_R32_UINT,4,VK_IMAGE_USAGE_STORAGE_BIT);
    auto& offset=gpu.image(W,P,VK_FORMAT_R8_UNORM,1,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    std::array<Image*,2> history, derivative, temporal;
    for (int i=0;i<2;++i) {
      history[i]=&gpu.image(OW,OH,VK_FORMAT_B10G11R11_UFLOAT_PACK32,4,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      derivative[i]=&gpu.image(W,P,VK_FORMAT_R8G8B8A8_SNORM,4,VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      if(!temporal_alias)temporal[i]=&gpu.image(W,P,VK_FORMAT_R8G8B8A8_SNORM,4);
    }
    Buffer* shared_input = nullptr;
    Buffer* shared_kpn = nullptr;
    Buffer* shared_temporal = nullptr;
#ifdef NX_NSS_BOUNDARY_SHARING
    if (boundary) {
      shared_input = &gpu.borrow(boundary->buffers[0], boundary->device);
      shared_kpn = &gpu.borrow(boundary->buffers[1], boundary->device);
      shared_temporal = &gpu.borrow(boundary->buffers[2], boundary->device, temporal_alias);
      require(shared_input->size == INPUT_BYTES && shared_kpn->size == KPN_BYTES &&
              shared_temporal->size == TEMPORAL_BYTES, "NSS boundary size mismatch");
    }
#else
    require(!boundary, "Boundary sharing is not built into this runtime");
#endif
    auto& input=shared_input ? *shared_input : gpu.buffer(INPUT_BYTES,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,optimized);
    report["input_memory"]={{"type_index",input.memory_type_index},
      {"properties",input.memory_properties},{"cached_requested",optimized},
      {"host_cached",bool(input.memory_properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)},
      {"host_coherent",bool(input.memory_properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}};
    auto& kpn=shared_kpn ? *shared_kpn : gpu.buffer(KPN_BYTES,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if(temporal_alias) {
      require(shared_temporal,"Temporal alias needs the VGF boundary allocation");
      temporal[0]=temporal[1]=&gpu.linear_temporal_alias(*shared_temporal);
      report["buffer_interop"]="Delegate-owned linear tensor/buffer/image aliases; one synchronous frame submit. No CPU boundary copies or temporal GPU image copy.";
      report["temporal_alias_layout"]={{"format","R8G8B8A8_SNORM"},{"tiling","linear"},{"image_layout","GENERAL"},
        {"row_pitch_bytes",W*4},{"allocation_bytes",shared_temporal->allocation_bytes},{"memory_type",shared_temporal->memory_type_index}};
    }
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
    struct ResidentFrame {Frame frame;Image* colour;Image* depth;Image* motion;};
    std::vector<ResidentFrame> resident;
    const auto residency_start=Clock::now();
    if(resident_inputs) {
      for(const auto& item:frames) {
        auto f=load_frame(sequence.parent_path(),item);
        require(!f.seed,"Resident recurrent replay forbids captured intermediate history seeds");
        if(f.reset)std::fill(f.motion.begin(),f.motion.end(),0);
        auto* c=&gpu.image(W,H,VK_FORMAT_B10G11R11_UFLOAT_PACK32,4);
        auto* d=&gpu.image(W,H,VK_FORMAT_R32_SFLOAT,4);
        auto* m=&gpu.image(W,H,VK_FORMAT_R16G16_SFLOAT,4);
        gpu.begin();gpu.record_upload(*c,f.colour.data(),f.colour.size());gpu.record_upload(*d,f.depth.data(),f.depth.size());
        gpu.record_upload(*m,f.motion.data(),f.motion.size());gpu.submit();
        gpu.release_staging(*c);gpu.release_staging(*d);gpu.release_staging(*m);
        if(!f.save)Bytes().swap(f.colour);
        Bytes().swap(f.depth);Bytes().swap(f.motion);
        resident.push_back({std::move(f),c,d,m});
      }
    }
    report["resident_input_setup_ms"]=elapsed(residency_start);
    report["resident_input_pixel_bytes"]=resident_inputs ? frames.size()*size_t(W)*H*12 : 0;
    report["resident_scope"]="Captured inputs uploaded once before replay, transient upload buffers released. Renderer work is not simulated; temporal recurrence and ET execution remain real.";
    report["initialization_ms"]=elapsed(init_start);
    report["startup_ms"]={{"app_vulkan_context",context_init_ms},
      {"app_resources_shaders_pipelines",report["initialization_ms"].get<double>()-context_init_ms}};
    if (command_stream) gpu.enable_command_stream();
    int previous=0;
    HistoryState state;
    require(duration==0 || (resident_inputs && command_stream),"Sustained mode requires resident fused pipeline");
    report["sustained_seconds_requested"]=duration;report["target_fps"]=fps;
    report["replay_scope"]="Captured scene cycles; explicit history reset at each cycle, no intervening uploads or readbacks; source rendering not simulated";
    const auto loop_start=Clock::now();auto next_due=loop_start;
    size_t iteration=0;
    for(; iteration<frames.size() || (duration>0 && (iteration%frames.size()!=0 || elapsed(loop_start)<duration*1000));++iteration) {
      const size_t index=iteration%frames.size();
      if(fps>0 && iteration)std::this_thread::sleep_until(next_due);
      const auto wake=Clock::now();
      const double late_ms=std::max(0.0,std::chrono::duration<double,std::milli>(wake-next_due).count());
      if(fps>0) next_due=std::max(next_due+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0/fps)),wake);

      const auto frame_start=Clock::now();
      auto frame=resident_inputs ? resident[index].frame : load_frame(sequence.parent_path(),frames[index]);
      const auto load_ms=elapsed(frame_start); const auto processing_start=Clock::now();
      const uint64_t frame_boot_start=boot_ns();trace.begin("NSS_FRAME");
      const auto setup_start=Clock::now();
      const auto submits_before=gpu.submission_count;
      gpu.gpu_intervals=Json::array();
      state.prepare(frame);
      gpu.sample_frame=true;
      if (optimized) {gpu.begin();gpu.frame_timestamp(false);}
      const auto upload=[&](Image& image,const Bytes& bytes) {
        if (optimized) gpu.record_upload(image,bytes.data(),bytes.size());
        else gpu.upload(image,bytes);
      };
      const auto clear_image=[&](Image& image,std::array<float,4> value) {
        if (optimized) gpu.record_clear(image,value); else gpu.clear(image,value);
      };
      if(frame.reset) {
        clear_image(*history[previous],{0,0,0,0});
        clear_image(*temporal[previous],temporal_border); clear_image(*derivative[previous],derivative_border);
      } else if(frame.seed) {
        upload(*history[previous],frame.seed_colour);
        upload(*temporal[previous],frame.seed_temporal); upload(*derivative[previous],frame.seed_derivative);
      }
      if(resident_inputs) {
        auto& r=resident[index];
        gpu.bind_image(scatter,0,0,*r.motion,nearest);gpu.bind_image(scatter,0,1,*r.depth,nearest);
        gpu.bind_image(pre,0,0,*r.colour,linear);gpu.bind_image(pre,0,1,*r.depth,nearest);gpu.bind_image(pre,0,2,*r.motion,nearest);
        gpu.bind_image(post,0,0,*r.colour,linear);gpu.bind_image(post,0,4,*r.motion,nearest);
      } else {upload(colour,frame.colour); upload(depth,frame.depth); upload(motion,frame.motion);}
      const int next=1-previous;
      gpu.bind_image(pre,0,3,*history[previous],linear);
      gpu.bind_image(pre,0,4,*temporal[previous],feedback_sampler);
      gpu.bind_image(pre,0,6,*derivative[previous],derivative_sampler);
      const auto upload_ms=elapsed(setup_start); const auto pre_start=Clock::now();
      if (!optimized) gpu.begin();
      gpu.begin_interval("depth_scatter");
      gpu.dispatch(clear,frame.scatter_push); gpu.dispatch(scatter,frame.scatter_push);
      gpu.end_interval(); gpu.begin_interval("preprocess");
      gpu.dispatch(pre,frame.pre_push,pre_target[next]); gpu.end_interval();
      if (boundary && !frame.save) gpu.barrier(); else gpu.host_read();
      if (!command_stream) gpu.submit();
      const auto pre_ms=elapsed(pre_start); const auto input_start=Clock::now();
      if (!boundary) gpu.invalidate(input);
      const auto* ptr=static_cast<const uint8_t*>(input.mapped);
      Bytes copied_input;
      if (!optimized) copied_input.assign(ptr,ptr+INPUT_BYTES);
      ByteView core_input{optimized ? ptr : copied_input.data(), INPUT_BYTES};
      const auto input_readback_ms=elapsed(input_start);
      double output_upload_ms=0, post_ms=0;
#ifdef NX_NSS_COMMAND_STREAM
      executorch::backends::vgf::VgfPreparedSubmit request;
      request.expected_device=gpu.device; request.expected_queue_family_index=gpu.family; request.resources=gpu_owner;
      if (command_stream) {
        const auto output_start=Clock::now();
        gpu.begin_consumer();
        gpu.begin_interval("temporal_copy");
        if(!temporal_alias)gpu.record_from_buffer(*temporal[next],*shared_temporal);
        gpu.end_interval();
        gpu.bind_image(post,0,1,*history[previous],linear);
        gpu.bind_image(post,0,3,*temporal[next],transparent);
        output_upload_ms=elapsed(output_start);
        const auto post_start=Clock::now();
        gpu.begin_interval("postprocess");
        gpu.dispatch(post,frame.post_push,post_target[next]); gpu.end_interval();
        if (frame.save) gpu.host_read();
        gpu.frame_timestamp(true);
        gpu.finish_consumer();
        post_ms=elapsed(post_start);
        request.producer=gpu.stream_pre; request.consumer=gpu.stream_post;
      }
#endif
      const auto core_start=Clock::now();
      const auto calls_before=delegate_calls();
      trace.begin("NSS_ET_CALL");
      auto queued=boundary->execution->enqueue(request);
      require(queued.ok(), "Prepared frame enqueue failed");
      auto token=std::move(queued.get());
      const auto enqueue_ms=elapsed(core_start);
      const auto initial_status=token.poll();
      require(initial_status==VK_SUCCESS || initial_status==VK_NOT_READY, "Prepared completion query failed");
      const auto completion_start=Clock::now();
      if (!deferred) NSS_VK(token.wait(UINT64_MAX));
      // Independent CPU bookkeeping is allowed here. No boundary access or
      // descriptor/resource mutation until completion is observed below.
      CoreResult core;
      core.kpn={static_cast<const uint8_t*>(boundary->buffers[1].mapped),KPN_BYTES};
      core.temporal={static_cast<const uint8_t*>(boundary->buffers[2].mapped),TEMPORAL_BYTES};
      if (deferred) NSS_VK(token.wait(UINT64_MAX));
      const auto completion_wait_ms=elapsed(completion_start);
      trace.end();
      core.method_ms=elapsed(core_start);
      token.reset();
      record_delegate_call();
      const auto core_kpn=core.kpn, core_temporal=core.temporal;
      require(delegate_calls()==calls_before+(backend=="VgfBackend"?1:0),"Unexpected VGF delegate execution count");
      require(core_kpn.size()==KPN_BYTES && core_temporal.size()==TEMPORAL_BYTES,"Neural callback violated NSS output contract");
      require(core_kpn.data() && core_temporal.data(),"Neural callback returned null storage");
      const auto et_ms=elapsed(core_start); const auto output_start=Clock::now();
#ifdef NX_NSS_COMMAND_STREAM
      if (command_stream) {
        gpu.complete_command_stream(core.method_ms);
        gpu.sample_frame=false;
      }
#endif
      if (boundary) {
        require(core_input.data() == input.mapped && core_kpn.data() == kpn.mapped &&
                core_temporal.data() == shared_temporal->mapped, "ET did not retain the borrowed boundary pointers");
        if (!command_stream) { gpu.begin(); gpu.record_from_buffer(*temporal[next], *shared_temporal); }
      } else {
        std::memcpy(kpn.mapped,core_kpn.data(),KPN_BYTES); gpu.flush(kpn);
        if (optimized) {
          gpu.begin(); gpu.record_upload(*temporal[next],core_temporal.data(),core_temporal.size());
        } else gpu.upload(*temporal[next],core_temporal.data(),core_temporal.size());
      }
      if (!command_stream) {
        gpu.bind_image(post,0,1,*history[previous],linear);
        gpu.bind_image(post,0,3,*temporal[next],transparent);
        output_upload_ms=elapsed(output_start); const auto post_start=Clock::now();
        if (!optimized) gpu.begin();
        gpu.begin_interval("postprocess");
        gpu.dispatch(post,frame.post_push,post_target[next]); gpu.end_interval(); gpu.submit();
        post_ms=elapsed(post_start);
      }
      previous=next;
      state.commit(frame);
      const auto processing_ms=elapsed(processing_start);const uint64_t frame_boot_end=boot_ns();trace.end(); const auto save_start=Clock::now();
      Json row={{"frame",index},{"iteration",iteration},{"cycle",iteration/frames.size()},
        {"loop_elapsed_ms",elapsed(loop_start)},{"frame_boot_start_ns",frame_boot_start},{"frame_boot_end_ns",frame_boot_end},{"pacing_lateness_ms",late_ms},{"reset",frame.reset},{"captured_history_seed",frame.seed},
        {"load_ms",load_ms},{"upload_and_history_ms",upload_ms},{"preprocess_ms",pre_ms},
        {"input_readback_ms",input_readback_ms},{"executorch_call_ms",et_ms},{"prepared_completion_ms",core.method_ms},
        {"application_submissions",gpu.submission_count-submits_before},
        {"application_waits",gpu.submission_count-submits_before},
        {"delegate_submissions",backend=="VgfBackend" ? 1 : 0},
        {"delegate_waits",backend=="VgfBackend" ? 1 : 0},
        {"frame_submission_count",gpu.submission_count-submits_before+(backend=="VgfBackend" ? 1 : 0)},
        {"frame_wait_count",gpu.submission_count-submits_before+(backend=="VgfBackend" ? 1 : 0)},
        {"adapter_payload_copy_bytes",backend=="VgfBackend" ? Json(optimized ? 0 : INPUT_BYTES+KPN_BYTES+TEMPORAL_BYTES) : Json(nullptr)},
        {"input_readback_copy_bytes",optimized ? 0 : INPUT_BYTES},
        {"output_upload_ms",output_upload_ms},{"postprocess_ms",post_ms},{"processing_ms",processing_ms}};
      row["enqueue_ms"]=enqueue_ms;
      row["completion_wait_ms"]=completion_wait_ms;
      row["completion_deferred"]=deferred;
      row["ready_at_enqueue"]=initial_status==VK_SUCCESS;
      if (gpu_timestamps) row["gpu_intervals"]=gpu.gpu_intervals;
      if(duration==0 && (frame.save || frame.save_linear)) {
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
        if (boundary) {
          // Inspection only, after processing and GPU completion. Steady-state
          // frames never read the boundary on the CPU or invalidate its caches.
          gpu.invalidate(input); gpu.invalidate(kpn); gpu.invalidate(*shared_temporal);
        }
        // Raw scene-linear packed output preserves values for later numerical
        // qualification. Never evaluate model fidelity on tone-mapped PNG alone.
        write(output/(std::string(prefix)+"-input.i8"),core_input.data(),core_input.size());
        write(output/(std::string(prefix)+"-kpn.i8"),core_kpn.data(),core_kpn.size());
        write(output/(std::string(prefix)+"-temporal.i8"),core_temporal.data(),core_temporal.size());
        row["output_png"]=output_png.filename().string(); row["input_png"]=input_png.filename().string();
        }
      }
      row["save_ms"]=elapsed(save_start); row["total_frame_ms"]=elapsed(frame_start);
      report["frames"].push_back(row); report["status"]="running";
      if (!defer_report) save_report();
      if (!benchmark) std::fprintf(stderr,"NSS frame %zu: pre %.3f, ET %.3f, post %.3f, processing %.3f ms\n",index,pre_ms,et_ms,post_ms,processing_ms);
    }
    report["loop_elapsed_ms"]=elapsed(loop_start);
    if(duration>0) {
      const auto packed=gpu.download(*history[previous]);
      char name[64];std::snprintf(name,sizeof(name),"frame-%03zu-linear-r11g11b10.bin",frames.size()-1);
      write(output/name,packed.data(),packed.size());
    }
    report["vgf_delegate_calls"]=delegate_calls();
    report["prepared_execution_calls"]=iteration;
    report["status"]="executed_quality_unvalidated"; save_report(); return report;
  } catch(const std::exception& e) {
    report["status"]="failed"; report["error"]=e.what(); save_report(); throw;
  }
}
} // namespace nx_nss
