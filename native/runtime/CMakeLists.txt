cmake_minimum_required(VERSION 3.24)
project(nx_executorch_android LANGUAGES C CXX)

if(NOT NX_EXECUTORCH_SOURCE)
    message(FATAL_ERROR "Set NX_EXECUTORCH_SOURCE to the pinned ExecuTorch source tree")
endif()
set(CMAKE_SKIP_INSTALL_RULES ON)
add_subdirectory("${NX_EXECUTORCH_SOURCE}" executorch)


# Keep native replay diagnostics in the caller's log, without clearing or
# collecting unrelated entries from the device-wide Android logcat buffer.
target_sources(executor_runner PRIVATE runner_logging.cpp)

# Build the pinned upstream executor_runner with an optional NSS image flow.
# Its PTE loader, method allocator, EventTracer and VGF invocation are retained.
# The generated source is a checked adaptation, recorded by the
# build tool. This target does not alter the retained baseline executables.
set(NX_NSS_MAIN "${CMAKE_CURRENT_SOURCE_DIR}/../../.cache/nss-runner-source/executor_runner.cpp")
if(EXISTS "${NX_NSS_MAIN}")
    add_executable(nss_executor_runner "${NX_NSS_MAIN}"
        nss/et_flow.cpp nss/pipeline.cpp nss/logging.cpp image_codec.cpp)
    target_compile_features(nss_executor_runner PRIVATE cxx_std_17)
    foreach(prop LINK_LIBRARIES INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_OPTIONS)
        get_target_property(value executor_runner ${prop})
        if(value)
            set_property(TARGET nss_executor_runner APPEND PROPERTY ${prop} "${value}")
        endif()
    endforeach()
    target_include_directories(nss_executor_runner PRIVATE nss
        "${NX_EXECUTORCH_SOURCE}/third-party/json/single_include"
        "${NX_EXECUTORCH_SOURCE}/backends/vulkan/third-party/Vulkan-Headers/include")
    target_compile_options(nss_executor_runner PRIVATE -fexceptions)
    target_link_libraries(nss_executor_runner PRIVATE extension_data_loader dl)
endif()

add_executable(nx_benchmark_runner benchmark_runner.cpp)
target_compile_features(nx_benchmark_runner PRIVATE cxx_std_17)
target_link_libraries(nx_benchmark_runner PRIVATE
    executorch extension_module_static extension_tensor extension_threadpool
    portable_ops_lib quantized_ops_lib executorch_backends)
