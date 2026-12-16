// SPDX-License-Identifier: Apache-2.0
#include "gpu_boundary.h"
#include "pipeline.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <executorch/backends/arm/runtime/VGFSharedDevice.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanDeviceRegistry.h>
#include <executorch/backends/arm/runtime/VGFPreparedExecution.h>
#include <executorch/examples/arm/vgf_async/application_allocations.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <memory>
#include <stdexcept>
using namespace executorch::runtime;
namespace shared_vk = executorch::backends::vulkan_shared;
struct SharedRegistration {
  shared_vk::SharedVulkanDevicePtr device;
  ~SharedRegistration() {
    auto& registry = shared_vk::SharedVulkanDeviceRegistry::Get();
    const shared_vk::SharedVulkanDeviceKey key{"nss-main", 0};
    if (registry.lookup(key) == device) {
      (void)registry.unregister_device(key);
    }
  }
};
namespace ext = executorch::extension;
namespace vgf = executorch::backends::vgf;
namespace nx_nss {
static size_t calls = 0;
void benchmark_logging(bool) {}
size_t delegate_calls() { return calls; }
void record_delegate_call() { ++calls; }
} // namespace nx_nss
static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
struct Storage {
  // Destruction order: manager/allocators/storage -> Program -> loader.
  std::unique_ptr<ext::FileDataLoader> loader;
  std::unique_ptr<Program> program;
  ext::TensorPtr input_tensor;
  std::vector<uint8_t> arena;
  std::unique_ptr<MemoryAllocator> allocator;
  std::vector<std::vector<uint8_t>> planned_storage;
  std::vector<Span<uint8_t>> spans;
  std::unique_ptr<HierarchicalAllocator> planned;
  std::unique_ptr<MemoryManager> manager;
};

int main(int argc, char **argv) {
  try {
    require(argc == 7 || argc == 8,
            "Usage: runner MODEL SEQUENCE SHADERS "
            "separate|combined|deferred OUTPUT resident|streamed "
            "[owned|external|registered]");
    const std::string mode = argv[4];
    require(mode == "separate" || mode == "combined" || mode == "deferred",
            "Invalid mode");
    const std::string residency = argv[6];
    require(residency == "resident" || residency == "streamed",
            "Invalid residency");
    setenv("ET_VGF_PREPARED_GRAPHICS", "1", 1);
    setenv("EXECUTORCH_VGF_FUSED_REQUIRE_GRAPHICS_QUEUE", "1", 1);
    setenv("ET_VGF_ZERO_COPY", "1", 1);
    setenv("NX_NSS_RESIDENT_INPUTS", residency == "resident" ? "1" : "0", 1);
    setenv("NX_NSS_DEFER_REPORT", "1", 1);
    setenv("NX_NSS_DEFER_COMPLETION", mode == "deferred" ? "1" : "0", 1);
    setenv("NX_VGF_COMMAND_STREAM", mode == "separate" ? "0" : "1", 1);
    setenv("NX_VGF_SHARE_CONTEXT", "1", 1);
    setenv("NX_NSS_TEMPORAL_ALIAS", "0", 1);
    using StartupClock = std::chrono::steady_clock;
    const auto startup_begin = StartupClock::now();
    runtime_init();
    shared_vk::SharedVulkanRuntimeConfig config;
    config.device_name = "nss-main";
    config.device_mode = shared_vk::SharedDeviceMode::kCreateOnly;
    auto device = vgf::resolve_vgf_shared_device(config);
    require(device.ok(), "Shared VGF device creation failed");
    SharedRegistration registration{device.get()};
    const std::string allocation_mode = argc == 8 ? argv[7] : "owned";
    require(allocation_mode == "owned" || allocation_mode == "external" ||
                allocation_mode == "registered",
            "Invalid allocation mode");
    auto registered = std::make_shared<vgf_example::RegisteredAllocations>();
    vgf_example::RegistrationGuard guard{"nss-frame"};
    BackendOptions<3> options;
    require(options.set_option("vulkan_shared_device_name", "nss-main") == Error::Ok &&
            options.set_option("vulkan_shared_device_mode", "lookup_only") == Error::Ok,
            "Shared device options failed");
    LoadBackendOptionsMap backend_options;
    if (allocation_mode == "registered") {
      require(vgf::register_external_io(
                  guard.name, vgf_example::nss_registration(registered)) ==
                  Error::Ok,
              "Registration failed");
      require(options.set_option(vgf::kExternalIOOption, guard.name) == Error::Ok, "External IO option failed");
    }
    require(backend_options.set_options("VgfBackend", options.view()) == Error::Ok, "VGF options failed");
    auto storage = std::make_shared<Storage>();
    auto loader = ext::FileDataLoader::from(argv[1]);
    require(loader.ok(), "Cannot open PTE");
    storage->loader =
        std::make_unique<ext::FileDataLoader>(std::move(loader.get()));
    auto program = Program::load(storage->loader.get());
    require(program.ok(), "Cannot load PTE");
    storage->program = std::make_unique<Program>(std::move(program.get()));
    auto meta = storage->program->method_meta("forward");
    require(meta.ok(), "No forward method");
    require(meta->is_direct_static_delegate("VgfBackend") &&
                meta->num_inputs() == 1 && meta->num_outputs() == 2,
            "Expected direct NSS graph");
    storage->arena.resize(16 * 1024 * 1024);
    storage->allocator = std::make_unique<MemoryAllocator>(
        storage->arena.size(), storage->arena.data());
    storage->planned_storage.reserve(meta->num_memory_planned_buffers());
    for (size_t i = 0; i < meta->num_memory_planned_buffers(); ++i) {
      auto bytes = meta->memory_planned_buffer_size(i);
      require(bytes.ok(), "Cannot inspect planned buffers");
      storage->planned_storage.emplace_back(bytes.get());
      auto &buffer = storage->planned_storage.back();
      storage->spans.emplace_back(buffer.data(), buffer.size());
    }
    storage->planned = std::make_unique<HierarchicalAllocator>(
        Span<Span<uint8_t>>(storage->spans.data(), storage->spans.size()));
    storage->manager = std::make_unique<MemoryManager>(storage->allocator.get(),
                                                       storage->planned.get());
    const auto method_begin = StartupClock::now();
    auto loaded = storage->program->load_method(
        "forward", storage->manager.get(), nullptr, nullptr,
        &backend_options);
    require(loaded.ok(), "Method load failed");
    auto method = std::make_unique<Method>(std::move(loaded.get()));

    const auto method_loaded = StartupClock::now();
    vgf::VgfPreparedMethodResources resources;
    resources.backing_owner = storage;
    resources.method = std::move(method);
    auto result = vgf::prepare_vgf_method(std::move(resources));
    require(result.ok(), "Cannot prepare NSS Method");
    auto prepared = std::move(result.get());
    require(prepared.context().device == registration.device->device(),
            "VGF did not reuse the registered Vulkan device");
    const auto method_prepared = StartupClock::now();
    if (allocation_mode == "external") {
      auto application = vgf_example::allocate_io(prepared, 1, 2);
      require(prepared.bind_external_io(application) == Error::Ok,
              "Application allocation binding failed");
    }

    const auto external_bound = StartupClock::now();
    vgf::NssBoundaryLease boundary;
    boundary.execution = &prepared;
    boundary.device = prepared.context().device;
    const std::array<std::vector<int64_t>, 3> shapes{
        {{1, 544, 960, 12}, {1, 136, 240, 36}, {1, 544, 960, 4}}};
    vgf::VgfIOBindingSetRequest binding_request;
    binding_request.expected_device = boundary.device;
    binding_request.expected_queue_family_index =
        prepared.context().queue_family_index;
    for (size_t i = 0; i < shapes.size(); ++i) {
      size_t bytes = 1;
      for (auto dim : shapes[i])
        bytes *= static_cast<size_t>(dim);
      binding_request.bindings.push_back(
          {i == 0 ? vgf::SlotType::Input : vgf::SlotType::Output,
           i == 0 ? 0 : i - 1,
           vgf::ExternalIOTarget::Tensor,
           {shapes[i], VK_FORMAT_R8_SINT, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT}});
    }
    auto bindings = prepared.acquire_io_bindings(binding_request);
    require(bindings.ok(), "NSS tensor bindings rejected: "
                           "context/layout/format/usage/allocation mismatch");
    for (size_t i = 0; i < boundary.buffers.size(); ++i)
      boundary.buffers[i] = std::move(bindings->bindings[i].resource);
    const auto bindings_ready = StartupClock::now();
    const auto elapsed_ms = [](auto begin, auto end) {
      return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto report = nx_nss::run_pipeline(
        argv[2], argv[3], argv[5], true, "VgfBackend", true,
        std::getenv("NX_SUSTAIN_GPU_QUERIES") != nullptr, &boundary);
    report["startup"] = {
        {"scope", "Runtime initialization through prepared Method and acquired "
                  "IO bindings; excludes shader/pipeline construction, capture "
                  "uploads, first inference and process launch"},
        {"before_method_ms", elapsed_ms(startup_begin, method_begin)},
        {"method_load_ms", elapsed_ms(method_begin, method_loaded)},
        {"prepare_ms", elapsed_ms(method_loaded, method_prepared)},
        {"post_load_binding_ms", elapsed_ms(method_prepared, external_bound)},
        {"acquire_bindings_ms", elapsed_ms(external_bound, bindings_ready)},
        {"model_and_boundary_ready_ms",
         elapsed_ms(startup_begin, bindings_ready)}};
    report["runtime_program"] =
        "ExecuTorch main prepared VGF with direct GPU boundary sharing";
    report["shared_device_verified"] = true;
    report["execution_mode"] = mode;
    report["allocation_mode"] = allocation_mode;
    if (allocation_mode != "owned") {
      report["io_mode"] = "application_owned_shared_boundary";
      report["buffer_interop"] =
          "Application-owned buffers and same-device memory shared with VGF "
          "tensor views; nonzero allocation offsets. Temporal GPU copy "
          "retained.";
    }
    report["resource_binding_api"] =
        allocation_mode != "owned"
            ? "typed application-owned same-device Tensor binding set"
            : "typed VGF-owned Tensor binding set; no application resource "
              "import";
    const auto stats = prepared.allocation_stats();
    report["allocation_stats"] = {
        {"owned_boundary_allocations", stats.owned_boundary_allocations},
        {"owned_boundary_bytes", stats.owned_boundary_bytes},
        {"application_boundary_bindings", stats.application_boundary_bindings}};
    if (allocation_mode == "registered")
      require(stats.owned_boundary_allocations == 0 &&
                  stats.application_boundary_bindings == 3,
              "Redundant boundary allocation detected");
    report["game_engine_integration"] = false;
    report["overlap_experiment"] = false;
    const auto serialized = report.dump(2) + "\n";
    nx_nss::write(std::filesystem::path(argv[5]) / "pipeline.json",
                  serialized.data(), serialized.size());
    std::printf("PASS %s frames=%zu\n", mode.c_str(), report["frames"].size());
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
