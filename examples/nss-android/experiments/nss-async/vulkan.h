#pragma once
// Independent dispatch tables: do not overwrite the VGF backend's Volk globals.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef NX_NSS_CONTEXT_SHARING
#include "gpu_boundary.h"
#endif
#include "contracts.h"
#include "gpu_timing.h"
#ifdef NX_NSS_BOUNDARY_SHARING
#include "gpu_boundary.h"
#endif

namespace nx_nss {
#define NSS_INSTANCE_FUNCTIONS(X) \
  X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) \
  X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties) \
  X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceFormatProperties) \
  X(EnumerateDeviceExtensionProperties) X(CreateDevice) X(GetDeviceProcAddr)
#define NSS_DEVICE_FUNCTIONS(X) \
  X(DestroyDevice) X(GetDeviceQueue) X(DeviceWaitIdle) X(QueueSubmit) \
  X(CreateFence) X(DestroyFence) X(WaitForFences) X(ResetFences) \
  X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers) \
  X(ResetCommandPool) X(BeginCommandBuffer) X(EndCommandBuffer) \
  X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory) \
  X(AllocateMemory) X(FreeMemory) X(MapMemory) X(UnmapMemory) \
  X(FlushMappedMemoryRanges) X(InvalidateMappedMemoryRanges) \
  X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(GetImageMemoryRequirements2) X(GetImageSubresourceLayout) X(BindImageMemory) \
  X(CreateImageView) X(DestroyImageView) X(CreateSampler) X(DestroySampler) \
  X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) \
  X(DestroyDescriptorSetLayout) X(CreateDescriptorPool) X(DestroyDescriptorPool) \
  X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreatePipelineLayout) \
  X(DestroyPipelineLayout) X(CreateComputePipelines) X(CreateGraphicsPipelines) \
  X(DestroyPipeline) X(CreateRenderPass) X(DestroyRenderPass) \
  X(CreateFramebuffer) X(DestroyFramebuffer) X(CmdPipelineBarrier) \
  X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) X(CmdClearColorImage) \
  X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) \
  X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdDraw) \
  X(CreateQueryPool) X(DestroyQueryPool) X(CmdResetQueryPool) \
  X(CmdWriteTimestamp) X(GetQueryPoolResults)

struct Api {
  void* library = nullptr;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
  PFN_vkCreateInstance vkCreateInstance = nullptr;
#define DECLARE(name) PFN_vk##name vk##name = nullptr;
  NSS_INSTANCE_FUNCTIONS(DECLARE)
  NSS_DEVICE_FUNCTIONS(DECLARE)
#undef DECLARE
  void open() {
    library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    require(library, "Cannot load Android Vulkan loader");
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library, "vkGetInstanceProcAddr"));
    require(vkGetInstanceProcAddr, "Missing Vulkan loader entry");
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    require(vkCreateInstance, "Missing vkCreateInstance");
  }
  void instance(VkInstance instance) {
#define LOAD(name) vk##name = reinterpret_cast<PFN_vk##name>(vkGetInstanceProcAddr(instance, "vk" #name)); require(vk##name, "Missing vk" #name);
    NSS_INSTANCE_FUNCTIONS(LOAD)
#undef LOAD
  }
  void device(VkDevice device) {
#define LOAD(name) vk##name = reinterpret_cast<PFN_vk##name>(vkGetDeviceProcAddr(device, "vk" #name)); require(vk##name, "Missing vk" #name);
    NSS_DEVICE_FUNCTIONS(LOAD)
#undef LOAD
  }
  ~Api() { if (library) dlclose(library); }
};
inline void checked(VkResult result, const char* operation) {
  if (result != VK_SUCCESS) throw std::runtime_error(std::string(operation) + ": Vulkan " + std::to_string(result));
}
#define NSS_VK(expr) ::nx_nss::checked((expr), #expr)
struct Buffer {
  VkBuffer handle{}; VkDeviceMemory memory{}; void* mapped{}; size_t size{};
  uint32_t memory_type_index{};
  VkMemoryPropertyFlags memory_properties{};
  bool borrowed = false;
  size_t allocation_bytes = 0;
};
struct Image {
  VkImage handle{}; VkDeviceMemory memory{}; VkImageView view{};
  VkFormat format{}; uint32_t width{}, height{}; Buffer* staging{};
  bool borrowed_memory = false;
};
inline bool temporal_alias_compatible(const Buffer& source, const VkSubresourceLayout& layout,
    const VkMemoryRequirements& req, bool dedicated) {
  return source.memory_type_index<32 && !dedicated && req.size<=source.allocation_bytes &&
      (req.memoryTypeBits&(1u<<source.memory_type_index)) && layout.offset==0 &&
      layout.rowPitch==W*4 && layout.size>=TEMPORAL_BYTES && layout.size<=source.allocation_bytes;
}
struct Binding { uint32_t set, binding; VkDescriptorType type; };
struct Pass {
  VkPipeline pipeline{}; VkPipelineLayout layout{}; VkRenderPass render{};
  std::vector<VkDescriptorSetLayout> layouts;
  std::vector<VkDescriptorSet> sets;
  VkShaderStageFlags stage{};
  uint32_t width{}, height{}, push_size{};
};

class Gpu {
 public:
  Api api;
  VkInstance instance{};
  VkPhysicalDevice physical{};
  VkDevice device{};
  VkPhysicalDeviceProperties properties{};
  VkPhysicalDeviceMemoryProperties memory{};
  VkQueue queue{}; uint32_t family{};
  VkCommandPool pool{}; VkCommandBuffer command{}; VkFence fence{};
  VkCommandBuffer stream_pre{}, stream_post{};
  bool command_stream = false;
  bool stream_recorded = false;
  VkDescriptorPool descriptors{};
  bool optimized_coherency = false;
  bool shared_context_active = false;
#ifdef NX_NSS_CONTEXT_SHARING
  executorch::backends::vgf::VgfPreparedExecution* execution = nullptr;
  std::shared_ptr<void> context_owner;
  std::array<executorch::backends::vgf::VgfGpuBufferView,3> boundary_owners;
  void adopt_shared_context() {
    require(execution, "Prepared execution missing");
    context_owner = execution->retain_context();
    const auto context = execution->context();
    shared_context_active = true;
    instance = execution->instance(); physical = context.physical_device;
    device = context.device; family = context.queue_family_index;
    api.instance(instance); api.device(device);
    api.vkGetPhysicalDeviceProperties(physical, &properties);
    require(properties.apiVersion >= VK_API_VERSION_1_3 && properties.limits.maxPushConstantsSize >= 144,
            "Prepared NSS/VGF device capabilities insufficient");
    uint32_t count=0; api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    const auto required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_DATA_GRAPH_BIT_ARM;
    require(family < count && (families[family].queueFlags & required) == required,
            "Prepared NSS queue needs graphics/compute/data graphs");
    timestamp_valid_bits = families[family].timestampValidBits;
  }
#endif
  uint64_t submission_count = 0;
  bool recording = false;
  bool gpu_timestamps = false;
  bool whole_frame_queries = false;
  bool sample_frame = false;
  uint32_t timestamp_valid_bits = 0;
  VkQueryPool timestamp_pool{};
  std::vector<std::string> timestamp_labels;
  bool timestamp_interval_active = false;
  Json gpu_intervals = Json::array();
  std::vector<std::unique_ptr<Buffer>> buffers;
  std::vector<std::unique_ptr<Image>> images;
  std::vector<std::unique_ptr<Pass>> passes;
  std::vector<VkShaderModule> modules;
  std::vector<VkSampler> samplers;
  std::vector<VkFramebuffer> framebuffers;

  // Optional device factory for the independent SDK comparison. ET uses the
  // unchanged default path, including its shared-context registry.
  void init(void (*device_factory)(Gpu&) = nullptr) {
    api.open();
    if (device_factory) {
      device_factory(*this);
    } else {
#ifdef NX_NSS_CONTEXT_SHARING
    const char* sharing = std::getenv("NX_VGF_SHARE_CONTEXT");
    if (sharing && std::strcmp(sharing, "1") == 0) {
      adopt_shared_context();
    } else
#endif
    {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "NX Image Lab NSS ExecuTorch"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo = &app;
    NSS_VK(api.vkCreateInstance(&ci, nullptr, &instance)); api.instance(instance);
    uint32_t count=0; NSS_VK(api.vkEnumeratePhysicalDevices(instance, &count, nullptr));
    require(count > 0, "No Vulkan physical device");
    std::vector<VkPhysicalDevice> devices(count);
    NSS_VK(api.vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    // Android target has one physical GPU. Refuse ambiguous selection.
    require(count == 1, "Multiple GPUs: explicit matching with the ET delegate is required");
    physical = devices[0];
    api.vkGetPhysicalDeviceProperties(physical, &properties);
    require(properties.apiVersion >= VK_API_VERSION_1_2 && properties.limits.maxPushConstantsSize >= 144,
            "NSS shaders need Vulkan 1.2 and 144-byte push constants");
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.pNext=&border;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; features.pNext=&f12;
    api.vkGetPhysicalDeviceFeatures2(physical, &features);
    require(features.features.shaderInt16 && features.features.fragmentStoresAndAtomics &&
            f12.shaderFloat16 && f12.shaderInt8 && f12.storageBuffer8BitAccess && border.customBorderColors,
            "Missing NSS shader integer/FP16/storage/custom-border feature");
    NSS_VK(api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr));
    std::vector<VkExtensionProperties> extensions(count);
    NSS_VK(api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()));
    const char* extension = VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
    require(std::any_of(extensions.begin(), extensions.end(), [&](auto& x){return std::strcmp(x.extensionName, extension)==0;}),
            "Missing VK_EXT_custom_border_color");
    api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    family=count;
    for (uint32_t i=0; i<count; ++i)
      if ((families[i].queueFlags & (VK_QUEUE_COMPUTE_BIT|VK_QUEUE_GRAPHICS_BIT)) == (VK_QUEUE_COMPUTE_BIT|VK_QUEUE_GRAPHICS_BIT)) {family=i; break;}
    require(family < count, "No graphics+compute queue");
    timestamp_valid_bits=families[family].timestampValidBits;
    float priority=1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT enable_border{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    enable_border.customBorderColors=VK_TRUE;
    VkPhysicalDeviceVulkan12Features enable12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    enable12.pNext=&enable_border; enable12.shaderFloat16=VK_TRUE; enable12.shaderInt8=VK_TRUE;
    enable12.storageBuffer8BitAccess=VK_TRUE;
    VkPhysicalDeviceFeatures enable{}; enable.shaderInt16=VK_TRUE; enable.fragmentStoresAndAtomics=VK_TRUE;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.pNext=&enable12;
    di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi; di.pEnabledFeatures=&enable;
    di.enabledExtensionCount=1; di.ppEnabledExtensionNames=&extension;
    NSS_VK(api.vkCreateDevice(physical, &di, nullptr, &device)); api.device(device);
    api.vkGetDeviceQueue(device, family, 0, &queue);
    }
    }
    api.vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.queueFamilyIndex=family;
    NSS_VK(api.vkCreateCommandPool(device, &pi, nullptr, &pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool=pool; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=1;
    NSS_VK(api.vkAllocateCommandBuffers(device, &ai, &command));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; NSS_VK(api.vkCreateFence(device,&fi,nullptr,&fence));
    VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,40},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8},{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,8}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets=16; dpi.poolSizeCount=3; dpi.pPoolSizes=sizes;
    NSS_VK(api.vkCreateDescriptorPool(device,&dpi,nullptr,&descriptors));
    if (gpu_timestamps) {
      require(timestamp_valid_bits > 0 && timestamp_valid_bits <= 64 &&
              std::isfinite(properties.limits.timestampPeriod) && properties.limits.timestampPeriod > 0,
              "GPU diagnostics require valid queue timestamp bits and period; no fallback calibration");
      VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      query.queryType=VK_QUERY_TYPE_TIMESTAMP; query.queryCount=16;
      NSS_VK(api.vkCreateQueryPool(device,&query,nullptr,&timestamp_pool));
    }
  }
  uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i=0; i<memory.memoryTypeCount; ++i)
      if ((bits & (1u<<i)) && (memory.memoryTypes[i].propertyFlags & flags)==flags) return i;
    throw std::runtime_error("Required Vulkan memory type unavailable");
  }
  Buffer& buffer(size_t bytes, VkBufferUsageFlags usage, bool prefer_cached = false) {
    buffers.emplace_back(std::make_unique<Buffer>()); auto& b=*buffers.back(); b.size=bytes;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size=bytes; ci.usage=usage;
    NSS_VK(api.vkCreateBuffer(device,&ci,nullptr,&b.handle));
    VkMemoryRequirements req{}; api.vkGetBufferMemoryRequirements(device,b.handle,&req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=req.size;
    ai.memoryTypeIndex=memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (prefer_cached) {
      for (uint32_t i=0; i<memory.memoryTypeCount; ++i) {
        const auto flags=memory.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u<<i)) &&
            (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
          ai.memoryTypeIndex=i; break;
        }
      }
    }
    b.memory_type_index=ai.memoryTypeIndex;
    b.memory_properties=memory.memoryTypes[ai.memoryTypeIndex].propertyFlags;
    NSS_VK(api.vkAllocateMemory(device,&ai,nullptr,&b.memory));
    NSS_VK(api.vkBindBufferMemory(device,b.handle,b.memory,0));
    NSS_VK(api.vkMapMemory(device,b.memory,0,VK_WHOLE_SIZE,0,&b.mapped));
    return b;
  }
#ifdef NX_NSS_BOUNDARY_SHARING
  Buffer& borrow(const executorch::backends::vgf::NssBoundaryBuffer& source, VkDevice owner, bool image_only=false) {
    require(shared_context_active && owner == device && source.memory && source.mapped &&
            source.image_only==image_only && (source.buffer || (image_only && source.bytes==TEMPORAL_BYTES)),
            "Cannot borrow a boundary allocation from another Vulkan device");
    buffers.emplace_back(std::make_unique<Buffer>());
    auto& b = *buffers.back();
    b.handle = source.buffer; b.memory = source.memory; b.mapped = source.mapped;
    b.size = source.bytes; b.borrowed = true; b.memory_type_index = UINT32_MAX;
    b.allocation_bytes = source.memory_allocation_bytes;
    b.memory_type_index = source.memory_type_index;
    b.memory_properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        (source.coherent ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0);
    return b;
  }
#endif
  void flush(Buffer& b) {
    if (optimized_coherency && (b.memory_properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; r.memory=b.memory; r.size=VK_WHOLE_SIZE;
    NSS_VK(api.vkFlushMappedMemoryRanges(device,1,&r));
  }
  void invalidate(Buffer& b) {
    if (optimized_coherency && (b.memory_properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; r.memory=b.memory; r.size=VK_WHOLE_SIZE;
    NSS_VK(api.vkInvalidateMappedMemoryRanges(device,1,&r));
  }
  void enable_command_stream() {
    require(shared_context_active && !recording && !command_stream,
            "Command stream requires one shared Vulkan device");
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool=pool; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=1;
    NSS_VK(api.vkAllocateCommandBuffers(device,&ai,&stream_post));
    stream_pre=command; command_stream=true;
  }
  void begin() {
    require(!recording, "Command buffer already recording");
    require(!stream_recorded, "Previous command stream has not completed");
    if (command_stream) command=stream_pre;
    NSS_VK(api.vkResetCommandPool(device,pool,0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    NSS_VK(api.vkBeginCommandBuffer(command,&bi));
    recording=true;
    if (gpu_timestamps) {
      timestamp_labels.clear(); timestamp_interval_active=false;
      if(whole_frame_queries && sample_frame)timestamp_labels.push_back("whole_gpu_frame");
      api.vkCmdResetQueryPool(command,timestamp_pool,0,16);
    }
  }
  VkCommandBuffer finish_recording() {
    require(recording && !timestamp_interval_active, "Command buffer is not ready to finish");
    NSS_VK(api.vkEndCommandBuffer(command)); recording=false;
    return command;
  }
  void begin_consumer() {
    require(command_stream && recording && command==stream_pre,
            "Missing command stream producer");
    const bool stage_queries=gpu_timestamps && !whole_frame_queries && sample_frame;
    if(stage_queries) {
      require(!timestamp_interval_active && timestamp_labels.size()<8,
              "Invalid VGF boundary diagnostic interval");
      timestamp_boundary(static_cast<uint32_t>(timestamp_labels.size()*2));
      timestamp_labels.push_back("vgf_and_boundary");
    }
    finish_recording(); command=stream_post;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    NSS_VK(api.vkBeginCommandBuffer(command,&bi)); recording=true;
    // Preserve producer queries; reset the shared query pool only once/frame.
    if(stage_queries)timestamp_boundary(static_cast<uint32_t>(timestamp_labels.size()*2-1));
  }
  void finish_consumer() {
    require(command_stream && recording && command==stream_post,
            "Missing command stream consumer");
    finish_recording(); stream_recorded=true;
  }
  void complete_command_stream(double bound_ms) {
    require(command_stream && stream_recorded && !recording,
            "No recorded frame awaiting completion");
    collect_intervals(bound_ms); stream_recorded=false;
  }
  void begin_interval(const std::string& label) {
    if (!gpu_timestamps || whole_frame_queries) return;
    require(recording && !timestamp_interval_active && timestamp_labels.size()<8,
            "Invalid GPU diagnostic interval begin");
    timestamp_boundary(static_cast<uint32_t>(timestamp_labels.size()*2));
    timestamp_labels.push_back(label); timestamp_interval_active=true;
  }
  void end_interval() {
    if (!gpu_timestamps || whole_frame_queries) return;
    require(recording && timestamp_interval_active,"No active GPU diagnostic interval");
    timestamp_boundary(static_cast<uint32_t>(timestamp_labels.size()*2-1));
    timestamp_interval_active=false;
  }
  void frame_timestamp(bool end) {
    if(!gpu_timestamps || !whole_frame_queries)return;
    api.vkCmdWriteTimestamp(command,end ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        timestamp_pool,end ? 1 : 0);
  }
  void timestamp_boundary(uint32_t index) {
    // Diagnostic-only serialization keeps neighboring uploads/passes out of the
    // interval. This deliberately changes scheduling; never use for headline timing.
    barrier();
    api.vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamp_pool,index);
    barrier();
  }
  void barrier() {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT; m.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    api.vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&m,0,nullptr,0,nullptr);
  }
  void host_read() {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT; m.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    api.vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&m,0,nullptr,0,nullptr);
  }
  void submit() {
    require(recording, "No command buffer to submit");
    require(!timestamp_interval_active,"GPU diagnostic interval must be closed before submission");
    NSS_VK(api.vkEndCommandBuffer(command)); NSS_VK(api.vkResetFences(device,1,&fence));
    recording=false;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&command;
    const auto submitted=gpu_timestamps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    require(execution && execution->execute_commands(command) == executorch::runtime::Error::Ok,
            "Prepared auxiliary submission failed");
    ++submission_count;
    collect_intervals(gpu_timestamps ? std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-submitted).count() : 0);
  }
  void collect_intervals(double bound_ms) {
    if (gpu_timestamps && !timestamp_labels.empty()) {
      const uint32_t count=static_cast<uint32_t>(timestamp_labels.size()*2);
      std::array<std::array<uint64_t,2>,16> values{};
      NSS_VK(api.vkGetQueryPoolResults(device,timestamp_pool,0,count,count*sizeof(values[0]),
          values.data(),sizeof(values[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
      for (uint32_t i=0;i<count;i+=2) {
        require(values[i][1] && values[i+1][1],"GPU timestamp unavailable after completion");
        const auto ms=timestamp_duration_ms(values[i][0],values[i+1][0],timestamp_valid_bits,
            properties.limits.timestampPeriod,bound_ms);
        gpu_intervals.push_back({{"label",timestamp_labels[i/2]},{"duration_ms",ms},
            {"start_tick",values[i][0]},{"end_tick",values[i+1][0]},
            {"completion_bound_ms",bound_ms},{"submission",submission_count}});
      }
    }
  }
  Image& image(uint32_t w, uint32_t h, VkFormat format, size_t bpp, VkImageUsageFlags extra=0) {
    const auto usage=extra|VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkFormatProperties fp{}; api.vkGetPhysicalDeviceFormatProperties(physical,format,&fp);
    VkFormatFeatureFlags needed=VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_TRANSFER_SRC_BIT|VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (extra & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) needed|=VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    if (extra & VK_IMAGE_USAGE_STORAGE_BIT) needed|=VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT|VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
    if (format!=VK_FORMAT_R32_UINT && format!=VK_FORMAT_R32_SFLOAT && format!=VK_FORMAT_R8_UNORM)
      needed|=VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    require((fp.optimalTilingFeatures & needed)==needed, "NSS Vulkan image format features unavailable");
    images.emplace_back(std::make_unique<Image>()); auto& im=*images.back();
    im.width=w; im.height=h; im.format=format;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; ci.imageType=VK_IMAGE_TYPE_2D;
    ci.format=format; ci.extent={w,h,1}; ci.mipLevels=1; ci.arrayLayers=1;
    ci.samples=VK_SAMPLE_COUNT_1_BIT; ci.tiling=VK_IMAGE_TILING_OPTIMAL; ci.usage=usage;
    NSS_VK(api.vkCreateImage(device,&ci,nullptr,&im.handle));
    VkMemoryRequirements req{}; api.vkGetImageMemoryRequirements(device,im.handle,&req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=req.size;
    ai.memoryTypeIndex=memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    NSS_VK(api.vkAllocateMemory(device,&ai,nullptr,&im.memory)); NSS_VK(api.vkBindImageMemory(device,im.handle,im.memory,0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image=im.handle;
    vi.viewType=VK_IMAGE_VIEW_TYPE_2D; vi.format=format; vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    NSS_VK(api.vkCreateImageView(device,&vi,nullptr,&im.view));
    im.staging=&buffer(size_t(w)*h*bpp,VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    begin();
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout=VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.image=im.handle; barrier.subresourceRange=vi.subresourceRange;
    barrier.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    api.vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,nullptr,0,nullptr,1,&barrier);
    submit(); return im;
  }
  Image& linear_temporal_alias(Buffer& source) {
    require(shared_context_active && source.borrowed && source.size==TEMPORAL_BYTES &&
            source.memory_type_index<32 && source.allocation_bytes>=source.size,
            "Temporal alias requires verified delegate allocation metadata");
    const auto format=VK_FORMAT_R8G8B8A8_SNORM;
    VkFormatProperties fp{};api.vkGetPhysicalDeviceFormatProperties(physical,format,&fp);
    const auto needed=VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT|
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT|VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    require((fp.linearTilingFeatures&needed)==needed,"Linear temporal image sampling/transfer unsupported");
    images.emplace_back(std::make_unique<Image>());auto& im=*images.back();
    im.width=W;im.height=P;im.format=format;im.memory=source.memory;im.borrowed_memory=true;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ci.imageType=VK_IMAGE_TYPE_2D;
    ci.format=format;ci.extent={W,P,1};ci.mipLevels=1;ci.arrayLayers=1;
    ci.samples=VK_SAMPLE_COUNT_1_BIT;ci.tiling=VK_IMAGE_TILING_LINEAR;
    ci.usage=VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    NSS_VK(api.vkCreateImage(device,&ci,nullptr,&im.handle));
    VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,&dedicated};
    VkImageMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};info.image=im.handle;
    api.vkGetImageMemoryRequirements2(device,&info,&req);
    VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT,0,0};VkSubresourceLayout layout{};
    api.vkGetImageSubresourceLayout(device,im.handle,&sub,&layout);
    std::fprintf(stderr,"NSS_TEMPORAL_ALIAS_REQUIREMENTS offset=%llu row_pitch=%llu layout_bytes=%llu required_bytes=%llu allocation=%zu type_bits=%x memory_type=%u dedicated=%u\n",
        static_cast<unsigned long long>(layout.offset),static_cast<unsigned long long>(layout.rowPitch),
        static_cast<unsigned long long>(layout.size),static_cast<unsigned long long>(req.memoryRequirements.size),
        source.allocation_bytes,req.memoryRequirements.memoryTypeBits,source.memory_type_index,dedicated.requiresDedicatedAllocation);
    require(temporal_alias_compatible(source,layout,req.memoryRequirements,dedicated.requiresDedicatedAllocation),
            "Temporal alias layout/allocation incompatible; no copy fallback");
    NSS_VK(api.vkBindImageMemory(device,im.handle,source.memory,0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=im.handle;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;
    vi.format=format;vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    NSS_VK(api.vkCreateImageView(device,&vi,nullptr,&im.view));
    // The tensor and image remain host-accessible linear aliases in GENERAL.
    // This initial transition precedes all reset/seed/graph writes.
    begin();VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED;barrier.newLayout=VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.image=im.handle;barrier.subresourceRange=vi.subresourceRange;
    barrier.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    api.vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,nullptr,0,nullptr,1,&barrier);
    submit();
    // Staging is only used for optional explicit history seeding, never per-frame output copies.
    im.staging=&buffer(TEMPORAL_BYTES,VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    std::fprintf(stderr,"NSS_TEMPORAL_ALIAS row_pitch=%llu bytes=%llu allocation=%zu memory_type=%u\n",
        static_cast<unsigned long long>(layout.rowPitch),static_cast<unsigned long long>(req.memoryRequirements.size),
        source.allocation_bytes,source.memory_type_index);
    return im;
  }
  void release_staging(Image& im) {
    require(!recording && im.staging && !im.staging->borrowed,"Cannot release active/borrowed staging");
    auto* b=im.staging;
    api.vkUnmapMemory(device,b->memory);api.vkDestroyBuffer(device,b->handle,nullptr);api.vkFreeMemory(device,b->memory,nullptr);
    b->mapped=nullptr;b->handle=VK_NULL_HANDLE;b->memory=VK_NULL_HANDLE;
    im.staging=nullptr;
  }
  VkBufferImageCopy region(const Image& im) {
    VkBufferImageCopy r{}; r.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; r.imageExtent={im.width,im.height,1}; return r;
  }
  void record_upload(Image& im, const uint8_t* data, size_t size) {
    require(recording, "Upload requires a recording command buffer");
    require(data && size==im.staging->size, "Vulkan image upload size mismatch");
    // A staging buffer must not be reused until this batch has completed.
    std::memcpy(im.staging->mapped,data,size); flush(*im.staging);
    barrier(); auto r=region(im);
    api.vkCmdCopyBufferToImage(command,im.staging->handle,im.handle,VK_IMAGE_LAYOUT_GENERAL,1,&r);
    barrier();
  }
  void record_from_buffer(Image& im, Buffer& source) {
    require(recording && source.size == im.staging->size, "Boundary image copy size mismatch");
    barrier(); auto r = region(im);
    api.vkCmdCopyBufferToImage(command, source.handle, im.handle, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    barrier();
  }
  void upload(Image& im, const uint8_t* data, size_t size) {
    begin(); record_upload(im,data,size); submit();
  }
  void upload(Image& im, const Bytes& data) {
    upload(im,data.data(),data.size());
  }
  Bytes download(Image& im) {
    begin(); barrier(); auto r=region(im);
    api.vkCmdCopyImageToBuffer(command,im.handle,VK_IMAGE_LAYOUT_GENERAL,im.staging->handle,1,&r);
    host_read(); submit(); invalidate(*im.staging);
    const auto* p=static_cast<const uint8_t*>(im.staging->mapped); return Bytes(p,p+im.staging->size);
  }
  void record_clear(Image& im, std::array<float,4> rgba) {
    require(recording, "Clear requires a recording command buffer");
    barrier(); VkClearColorValue value{}; std::copy(rgba.begin(),rgba.end(),value.float32);
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    api.vkCmdClearColorImage(command,im.handle,VK_IMAGE_LAYOUT_GENERAL,&value,1,&range);
    barrier();
  }
  void clear(Image& im, std::array<float,4> rgba) {
    begin(); record_clear(im,rgba); submit();
  }
  VkSampler sampler(VkFilter filter, VkSamplerAddressMode mode,
                    const std::array<float,4>* custom=nullptr) {
    VkSamplerCustomBorderColorCreateInfoEXT colour{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    colour.format=VK_FORMAT_R8G8B8A8_SNORM;
    if (custom) std::copy(custom->begin(),custom->end(),colour.customBorderColor.float32);
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.pNext=custom?&colour:nullptr; ci.magFilter=filter; ci.minFilter=filter;
    ci.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST; ci.addressModeU=ci.addressModeV=ci.addressModeW=mode;
    ci.borderColor=custom?VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler s{}; NSS_VK(api.vkCreateSampler(device,&ci,nullptr,&s)); samplers.push_back(s); return s;
  }
  VkShaderModule shader(const std::filesystem::path& file) {
    auto bytes=read(file); require(bytes.size()%4==0 && bytes.size()>=20, "Invalid SPIR-V");
    std::vector<uint32_t> words(bytes.size()/4); std::memcpy(words.data(),bytes.data(),bytes.size());
    require(words[0]==0x07230203, "Bad SPIR-V magic");
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; ci.codeSize=bytes.size(); ci.pCode=words.data();
    VkShaderModule module{}; NSS_VK(api.vkCreateShaderModule(device,&ci,nullptr,&module)); modules.push_back(module); return module;
  }
  Pass& pass(const std::vector<Binding>& bindings, VkShaderStageFlags stage, uint32_t push_size) {
    passes.emplace_back(std::make_unique<Pass>()); auto& p=*passes.back(); p.stage=stage; p.push_size=push_size;
    uint32_t count=0; for (auto b:bindings) count=std::max(count,b.set+1);
    p.layouts.resize(count); p.sets.resize(count);
    for (uint32_t set=0; set<count; ++set) {
      std::vector<VkDescriptorSetLayoutBinding> entries;
      for (auto b:bindings) if(b.set==set) entries.push_back({b.binding,b.type,1,stage,nullptr});
      VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      ci.bindingCount=entries.size(); ci.pBindings=entries.data();
      NSS_VK(api.vkCreateDescriptorSetLayout(device,&ci,nullptr,&p.layouts[set]));
    }
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool=descriptors; ai.descriptorSetCount=count; ai.pSetLayouts=p.layouts.data();
    NSS_VK(api.vkAllocateDescriptorSets(device,&ai,p.sets.data()));
    VkPushConstantRange range{stage,0,push_size};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount=count; li.pSetLayouts=p.layouts.data(); li.pushConstantRangeCount=1; li.pPushConstantRanges=&range;
    NSS_VK(api.vkCreatePipelineLayout(device,&li,nullptr,&p.layout)); return p;
  }
  void compute(Pass& p, VkShaderModule module) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout=p.layout;
    ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,module,"main",nullptr};
    NSS_VK(api.vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&p.pipeline));
  }
  void graphics(Pass& p, VkShaderModule vert, VkShaderModule frag,
                uint32_t w, uint32_t h, const std::vector<VkFormat>& formats) {
    p.width=w; p.height=h;
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkAttachmentReference> references;
    for (auto format:formats) {
      VkAttachmentDescription a{}; a.format=format; a.samples=VK_SAMPLE_COUNT_1_BIT;
      a.loadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE; a.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
      a.stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE; a.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
      a.initialLayout=VK_IMAGE_LAYOUT_GENERAL; a.finalLayout=VK_IMAGE_LAYOUT_GENERAL;
      references.push_back({uint32_t(attachments.size()),VK_IMAGE_LAYOUT_GENERAL}); attachments.push_back(a);
    }
    VkSubpassDescription sub{}; sub.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount=references.size(); sub.pColorAttachments=references.data();
    VkRenderPassCreateInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO}; ri.attachmentCount=attachments.size();
    ri.pAttachments=attachments.data(); ri.subpassCount=1; ri.pSubpasses=&sub;
    NSS_VK(api.vkCreateRenderPass(device,&ri,nullptr,&p.render));
    VkPipelineShaderStageCreateInfo stages[]={{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_VERTEX_BIT,vert,"main",nullptr},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_FRAGMENT_BIT,frag,"main",nullptr}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport viewport{0,0,float(w),float(h),0,1}; VkRect2D scissor{{0,0},{w,h}};
    VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vs.viewportCount=1; vs.pViewports=&viewport; vs.scissorCount=1; vs.pScissors=&scissor;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode=VK_POLYGON_MODE_FILL; rs.cullMode=VK_CULL_MODE_NONE; rs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth=1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    std::vector<VkPipelineColorBlendAttachmentState> colour(formats.size());
    for (auto& c:colour) c.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO}; cb.attachmentCount=colour.size(); cb.pAttachments=colour.data();
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO}; ci.stageCount=2; ci.pStages=stages;
    ci.pVertexInputState=&vi; ci.pInputAssemblyState=&ia; ci.pViewportState=&vs; ci.pRasterizationState=&rs;
    ci.pMultisampleState=&ms; ci.pColorBlendState=&cb; ci.layout=p.layout; ci.renderPass=p.render;
    NSS_VK(api.vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&p.pipeline));
  }
  VkFramebuffer framebuffer(Pass& p, std::vector<VkImageView> attachments) {
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO}; ci.renderPass=p.render;
    ci.attachmentCount=attachments.size(); ci.pAttachments=attachments.data(); ci.width=p.width; ci.height=p.height; ci.layers=1;
    VkFramebuffer f{}; NSS_VK(api.vkCreateFramebuffer(device,&ci,nullptr,&f)); framebuffers.push_back(f); return f;
  }
  void bind_image(Pass& p, uint32_t set, uint32_t binding, Image& im, VkSampler sampler=VK_NULL_HANDLE) {
    VkDescriptorImageInfo info{sampler,im.view,VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet=p.sets.at(set); w.dstBinding=binding; w.descriptorCount=1;
    w.descriptorType=sampler?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w.pImageInfo=&info;
    api.vkUpdateDescriptorSets(device,1,&w,0,nullptr);
  }
  void bind_buffer(Pass& p, uint32_t set, uint32_t binding, Buffer& b) {
    VkDescriptorBufferInfo info{b.handle,0,b.size};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet=p.sets.at(set); w.dstBinding=binding; w.descriptorCount=1;
    w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo=&info; api.vkUpdateDescriptorSets(device,1,&w,0,nullptr);
  }
  void dispatch(Pass& p, const Bytes& push, VkFramebuffer target=VK_NULL_HANDLE) {
    require(push.size()==p.push_size, "Push-constant byte count mismatch"); barrier();
    const auto point=p.render?VK_PIPELINE_BIND_POINT_GRAPHICS:VK_PIPELINE_BIND_POINT_COMPUTE;
    if (p.render) {
      VkRenderPassBeginInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; ri.renderPass=p.render; ri.framebuffer=target;
      ri.renderArea={{0,0},{p.width,p.height}}; api.vkCmdBeginRenderPass(command,&ri,VK_SUBPASS_CONTENTS_INLINE);
    }
    api.vkCmdBindPipeline(command,point,p.pipeline);
    api.vkCmdBindDescriptorSets(command,point,p.layout,0,p.sets.size(),p.sets.data(),0,nullptr);
    api.vkCmdPushConstants(command,p.layout,p.stage,0,p.push_size,push.data());
    if (p.render) {api.vkCmdDraw(command,3,1,0,0); api.vkCmdEndRenderPass(command);}
    else api.vkCmdDispatch(command,(W/2+7)/8,(H/2+7)/8,1);
    barrier();
  }
  ~Gpu() {
    // All auxiliary work is synchronous; frame token drains before resource
    // retirement. Borrowed device teardown must not stall unrelated graphs.
    if (!shared_context_active && device && api.vkDeviceWaitIdle) api.vkDeviceWaitIdle(device);
    if (device && api.vkDestroyDevice) {
      if(timestamp_pool)api.vkDestroyQueryPool(device,timestamp_pool,nullptr);
      for (auto f:framebuffers) api.vkDestroyFramebuffer(device,f,nullptr);
      for (auto& p:passes) {
        if(p->pipeline)api.vkDestroyPipeline(device,p->pipeline,nullptr);
        if(p->render)api.vkDestroyRenderPass(device,p->render,nullptr);
        if(p->layout)api.vkDestroyPipelineLayout(device,p->layout,nullptr);
        for(auto l:p->layouts)if(l)api.vkDestroyDescriptorSetLayout(device,l,nullptr);
      }
      if(descriptors)api.vkDestroyDescriptorPool(device,descriptors,nullptr);
      for(auto s:modules)api.vkDestroyShaderModule(device,s,nullptr);
      for(auto s:samplers)api.vkDestroySampler(device,s,nullptr);
      for(auto& im:images) {
        if(im->view)api.vkDestroyImageView(device,im->view,nullptr);
        if(im->handle)api.vkDestroyImage(device,im->handle,nullptr);
        if(im->memory && !im->borrowed_memory)api.vkFreeMemory(device,im->memory,nullptr);
      }
      for(auto& b:buffers) {
        if (b->borrowed) continue;
        if(b->mapped)api.vkUnmapMemory(device,b->memory);
        if(b->handle)api.vkDestroyBuffer(device,b->handle,nullptr);
        if(b->memory)api.vkFreeMemory(device,b->memory,nullptr);
      }
      if(fence)api.vkDestroyFence(device,fence,nullptr);
      if(pool)api.vkDestroyCommandPool(device,pool,nullptr);
      if (!shared_context_active) api.vkDestroyDevice(device,nullptr);
    }
    if(!shared_context_active && instance && api.vkDestroyInstance)api.vkDestroyInstance(instance,nullptr);
  }
};
} // namespace nx_nss
