cmake_minimum_required(VERSION 3.24)
project(nss_async_foundation LANGUAGES C CXX)

if(NOT NSS_ET_SOURCE)
  message(FATAL_ERROR "Set NSS_ET_SOURCE to the main-based ExecuTorch worktree")
endif()
option(NSS_ASYNC_HOST_TESTS "Build mocked submission lifecycle tests" ON)
option(NSS_ASYNC_SANITIZE "Use address/undefined behavior sanitizers" OFF)

if(NSS_ASYNC_HOST_TESTS)
  set(EXECUTORCH_BUILD_XNNPACK OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_CPUINFO OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_PTHREADPOOL OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_VULKAN OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_VGF OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_PORTABLE_OPS OFF CACHE BOOL "" FORCE)
  set(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON CACHE BOOL "" FORCE)
  set(Python3_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/../../.cache/nss-dec/venv/bin/python" CACHE FILEPATH "")
  add_subdirectory("${NSS_ET_SOURCE}" executorch)
  enable_testing()
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  add_subdirectory("${NSS_ET_SOURCE}/third-party/googletest" googletest)
  add_executable(vgf_submission_test
    "${NSS_ET_SOURCE}/backends/arm/test/vgf_submission_test.cpp")
  target_compile_features(vgf_submission_test PRIVATE cxx_std_17)
  target_compile_options(vgf_submission_test PRIVATE -Wall -Wextra -Werror)
  target_include_directories(vgf_submission_test PRIVATE
    "${NSS_ET_SOURCE}/.."
    "${NSS_ET_SOURCE}/backends/vulkan/third-party/Vulkan-Headers/include")
  target_link_libraries(vgf_submission_test PRIVATE GTest::gtest_main)
  if(NSS_ASYNC_SANITIZE)
    target_compile_options(vgf_submission_test PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(vgf_submission_test PRIVATE -fsanitize=address,undefined)
  endif()
  add_executable(vgf_prepared_execution_test
    "${NSS_ET_SOURCE}/backends/arm/test/vgf_prepared_execution_test.cpp"
    "${NSS_ET_SOURCE}/backends/arm/runtime/VGFPreparedExecution.cpp"
    "${NSS_ET_SOURCE}/backends/arm/runtime/VGFExternalIO.cpp")
  target_compile_features(vgf_prepared_execution_test PRIVATE cxx_std_17)
  target_compile_options(vgf_prepared_execution_test PRIVATE -Wall -Wextra -Werror)
  target_include_directories(vgf_prepared_execution_test PRIVATE
    "${NSS_ET_SOURCE}/.." "${NSS_ET_SOURCE}/runtime/core/portable_type/c10"
    "${CMAKE_BINARY_DIR}/schema/include" "${NSS_ET_SOURCE}/third-party/flatbuffers/include"
    "${NSS_ET_SOURCE}/backends/vulkan/third-party/Vulkan-Headers/include")
  target_link_libraries(vgf_prepared_execution_test PRIVATE GTest::gtest_main executorch_core)
  if(NSS_ASYNC_SANITIZE)
    target_compile_options(vgf_prepared_execution_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(vgf_prepared_execution_test PRIVATE -fsanitize=address,undefined)
  endif()
  include(GoogleTest)
  gtest_discover_tests(vgf_prepared_execution_test)
  gtest_discover_tests(vgf_submission_test)
else()
  add_subdirectory("${NSS_ET_SOURCE}" executorch)
endif()

set(VGF_ASYNC_INSPECT_ONLY ${NSS_ASYNC_HOST_TESTS} CACHE BOOL "" FORCE)
add_subdirectory("${NSS_ET_SOURCE}/examples/arm/vgf_async" vgf_async)
set_target_properties(vgf_async_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(NOT NSS_ASYNC_HOST_TESTS)
  add_executable(nss_async_frame_benchmark frame_benchmark.cpp frame_pipeline.cpp ../../native/runtime/image_codec.cpp)
  target_compile_features(nss_async_frame_benchmark PRIVATE cxx_std_17)
  target_compile_options(nss_async_frame_benchmark PRIVATE -fexceptions)
  target_compile_definitions(nss_async_frame_benchmark PRIVATE NX_NSS_CONTEXT_SHARING=1 NX_NSS_BOUNDARY_SHARING=1 NX_NSS_COMMAND_STREAM=1)
  target_include_directories(nss_async_frame_benchmark PRIVATE "${NSS_ET_SOURCE}/.."
    "${NSS_ET_SOURCE}/third-party/json/single_include"
    "${NSS_ET_SOURCE}/backends/vulkan/third-party/Vulkan-Headers/include"
    ../../native/runtime/nss ../../native/third_party/stb)
  target_link_libraries(nss_async_frame_benchmark PRIVATE executorch extension_data_loader extension_tensor vgf_backend vulkan_compute_api dl)
endif()

if(TARGET vgf_async_qualification)
  set_target_properties(vgf_async_qualification PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
