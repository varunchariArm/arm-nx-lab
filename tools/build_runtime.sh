#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the pinned Android VGF + XNNPACK + Vulkan command-line runtime.
set -euo pipefail
NX_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NX_ET="${NX_EXECUTORCH_SOURCE:-$NX_ROOT/.cache/src/executorch}"
NX_VGF="${NX_VGF_SOURCE:-$NX_ROOT/.cache/src/vgf-lib}"
NX_FB="${NX_VGF_FLATBUFFERS_SOURCE:-$NX_ROOT/.cache/src/vgf-flatbuffers}"
NX_OUT="$NX_ROOT/artifacts/runtime-1.5.1"
NX_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
NX_NDK="${ANDROID_NDK_HOME:-$NX_SDK/ndk/30.0.15729638}"
NX_JOBS="${NX_BUILD_JOBS:-8}"
export PATH="$NX_ROOT/.venv/bin:$PATH"

for NX_FILE in "$NX_ET/version.txt" "$NX_VGF/CMakeLists.txt" "$NX_FB/CMakeLists.txt" "$NX_NDK/build/cmake/android.toolchain.cmake"; do
  [[ -f "$NX_FILE" ]] || { echo "Missing dependency: $NX_FILE. See docs/NSS_GREENFIELD_SETUP.md." >&2; exit 1; }
done
[[ "$(cat "$NX_ET/version.txt")" == "1.5.1" ]] || { echo "ExecuTorch source must be 1.5.1" >&2; exit 1; }
command -v glslc >/dev/null || { echo "Install Vulkan SDK glslc" >&2; exit 1; }
mkdir -p "$NX_OUT"

cmake -S "$NX_VGF" -B "$NX_OUT/vgf-build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NX_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$NX_OUT/vgf-install" \
  -DCMAKE_INSTALL_LIBDIR=lib -DFLATBUFFERS_PATH="$NX_FB" \
  -DFLATBUFFERS_BUILD_FLATC=OFF -DFLATBUFFERS_INSTALL=OFF \
  -DML_SDK_VGF_LIB_BUILD_TOOLS=OFF -DML_SDK_VGF_LIB_BUILD_TESTS=OFF \
  -DML_SDK_VGF_LIB_BUILD_PYLIB=OFF -DML_SDK_VGF_LIB_BUILD_SHARED=OFF
cmake --build "$NX_OUT/vgf-build" --target vgf --parallel "$NX_JOBS"
cmake --install "$NX_OUT/vgf-build"

cmake -S "$NX_ROOT/native/runtime" -B "$NX_OUT/et-build" -G Ninja \
  -DNX_EXECUTORCH_SOURCE="$NX_ET" \
  -DCMAKE_TOOLCHAIN_FILE="$NX_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DPYTHON_EXECUTABLE="$NX_ROOT/.venv/bin/python" \
  -DEXECUTORCH_BUILD_PRESET_FILE="$NX_ET/tools/cmake/preset/android.cmake" \
  -DEXECUTORCH_VGF_ROOT="$NX_OUT/vgf-install" -DGLSLC_PATH="$(command -v glslc)" \
  -DEXECUTORCH_VULKAN_SHADER_COMPILE_NTHREADS="$NX_JOBS" \
  -DEXECUTORCH_BUILD_VGF=ON -DEXECUTORCH_BUILD_VULKAN=ON \
  -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_ANDROID_JNI=OFF \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON -DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=ON \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF -DEXECUTORCH_BUILD_KERNELS_LLM=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_LLM=OFF -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF -DEXECUTORCH_BUILD_LLAMA_JNI=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_TRAINING=OFF \
  -DEXECUTORCH_BUILD_DEVTOOLS=ON -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
  -DEXECUTORCH_ANDROID_PROFILING=ON -DFLATCC_ALLOW_WERROR=OFF
cmake --build "$NX_OUT/et-build" --target executor_runner nx_benchmark_runner --parallel "$NX_JOBS"
cp "$NX_NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$NX_OUT/libc++_shared.so"
cp "$NX_OUT/et-build/executorch/executor_runner" "$NX_OUT/executor_runner"
cp "$NX_OUT/et-build/nx_benchmark_runner" "$NX_OUT/nx_benchmark_runner"
"$NX_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip" --strip-unneeded "$NX_OUT/executor_runner" "$NX_OUT/nx_benchmark_runner" "$NX_OUT/libc++_shared.so"
python "$NX_ROOT/tools/runtime_manifest.py" "$NX_ET" "$NX_VGF" "$NX_FB" "$NX_NDK" "$NX_OUT"


echo "Built $NX_OUT/executor_runner; next apply the patch and build the NSS runner."
