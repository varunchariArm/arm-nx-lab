// SPDX-License-Identifier: Apache-2.0
#pragma once
// Independent dispatch tables: do not overwrite the VGF backend's Volk globals.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <memory>
#include "contracts.h"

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
  X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(BindImageMemory) \
  X(CreateImageView) X(DestroyImageView) X(CreateSampler) X(DestroySampler) \
  X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) \
  X(DestroyDescriptorSetLayout) X(CreateDescriptorPool) X(DestroyDescriptorPool) \
  X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreatePipelineLayout) \
  X(DestroyPipelineLayout) X(CreateComputePipelines) X(CreateGraphicsPipelines) \
  X(DestroyPipeline) X(CreateRenderPass) X(DestroyRenderPass) \
  X(CreateFramebuffer) X(DestroyFramebuffer) X(CmdPipelineBarrier) \
  X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) X(CmdClearColorImage) \
  X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) \
  X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdDraw)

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
struct Buffer { VkBuffer handle{}; VkDeviceMemory memory{}; void* mapped{}; size_t size{}; };
struct Image {
  VkImage handle{}; VkDeviceMemory memory{}; VkImageView view{};
  VkFormat format{}; uint32_t width{}, height{}; Buffer* staging{};
};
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
  VkDescriptorPool descriptors{};
  std::vector<std::unique_ptr<Buffer>> buffers;
  std::vector<std::unique_ptr<Image>> images;
  std::vector<std::unique_ptr<Pass>> passes;
  std::vector<VkShaderModule> modules;
  std::vector<VkSampler> samplers;
  std::vector<VkFramebuffer> framebuffers;

  void init() {
    api.open();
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
  }
  uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i=0; i<memory.memoryTypeCount; ++i)
      if ((bits & (1u<<i)) && (memory.memoryTypes[i].propertyFlags & flags)==flags) return i;
    throw std::runtime_error("Required Vulkan memory type unavailable");
  }
  Buffer& buffer(size_t bytes, VkBufferUsageFlags usage) {
    buffers.emplace_back(std::make_unique<Buffer>()); auto& b=*buffers.back(); b.size=bytes;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size=bytes; ci.usage=usage;
    NSS_VK(api.vkCreateBuffer(device,&ci,nullptr,&b.handle));
    VkMemoryRequirements req{}; api.vkGetBufferMemoryRequirements(device,b.handle,&req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=req.size;
    ai.memoryTypeIndex=memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    NSS_VK(api.vkAllocateMemory(device,&ai,nullptr,&b.memory));
    NSS_VK(api.vkBindBufferMemory(device,b.handle,b.memory,0));
    NSS_VK(api.vkMapMemory(device,b.memory,0,VK_WHOLE_SIZE,0,&b.mapped));
    return b;
  }
  void flush(Buffer& b) {
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; r.memory=b.memory; r.size=VK_WHOLE_SIZE;
    NSS_VK(api.vkFlushMappedMemoryRanges(device,1,&r));
  }
  void invalidate(Buffer& b) {
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; r.memory=b.memory; r.size=VK_WHOLE_SIZE;
    NSS_VK(api.vkInvalidateMappedMemoryRanges(device,1,&r));
  }
  void begin() {
    NSS_VK(api.vkResetCommandPool(device,pool,0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    NSS_VK(api.vkBeginCommandBuffer(command,&bi));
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
    NSS_VK(api.vkEndCommandBuffer(command)); NSS_VK(api.vkResetFences(device,1,&fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&command;
    NSS_VK(api.vkQueueSubmit(queue,1,&si,fence));
    NSS_VK(api.vkWaitForFences(device,1,&fence,VK_TRUE,60'000'000'000ull));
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
  VkBufferImageCopy region(const Image& im) {
    VkBufferImageCopy r{}; r.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1}; r.imageExtent={im.width,im.height,1}; return r;
  }
  void upload(Image& im, const Bytes& data) {
    require(data.size()==im.staging->size, "Vulkan image upload size mismatch");
    std::memcpy(im.staging->mapped,data.data(),data.size()); flush(*im.staging);
    begin(); barrier(); auto r=region(im);
    api.vkCmdCopyBufferToImage(command,im.staging->handle,im.handle,VK_IMAGE_LAYOUT_GENERAL,1,&r);
    barrier(); submit();
  }
  Bytes download(Image& im) {
    begin(); barrier(); auto r=region(im);
    api.vkCmdCopyImageToBuffer(command,im.handle,VK_IMAGE_LAYOUT_GENERAL,im.staging->handle,1,&r);
    host_read(); submit(); invalidate(*im.staging);
    const auto* p=static_cast<const uint8_t*>(im.staging->mapped); return Bytes(p,p+im.staging->size);
  }
  void clear(Image& im, std::array<float,4> rgba) {
    begin(); barrier(); VkClearColorValue value{}; std::copy(rgba.begin(),rgba.end(),value.float32);
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    api.vkCmdClearColorImage(command,im.handle,VK_IMAGE_LAYOUT_GENERAL,&value,1,&range);
    barrier(); submit();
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
    if (device && api.vkDeviceWaitIdle) api.vkDeviceWaitIdle(device);
    if (device && api.vkDestroyDevice) {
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
        if(im->memory)api.vkFreeMemory(device,im->memory,nullptr);
      }
      for(auto& b:buffers) {
        if(b->mapped)api.vkUnmapMemory(device,b->memory);
        if(b->handle)api.vkDestroyBuffer(device,b->handle,nullptr);
        if(b->memory)api.vkFreeMemory(device,b->memory,nullptr);
      }
      if(fence)api.vkDestroyFence(device,fence,nullptr);
      if(pool)api.vkDestroyCommandPool(device,pool,nullptr);
      api.vkDestroyDevice(device,nullptr);
    }
    if(instance && api.vkDestroyInstance)api.vkDestroyInstance(instance,nullptr);
  }
};
} // namespace nx_nss
