set -eu
ET=.cache/nss-dec/src/executorch
mkdir -p .cache/nss-dec/src .cache/src
python3.12 -m venv .cache/nss-dec/venv
. .cache/nss-dec/venv/bin/activate
python -m pip install PyYAML==6.0.3 packaging==25.0
git init "$ET"
git -C "$ET" remote add origin https://github.com/pytorch/executorch.git
git -C "$ET" fetch --depth 1 origin 7deb8293656234110e9a499ffcf370016e00452e
git -C "$ET" checkout --detach FETCH_HEAD
git -C "$ET" submodule update --init --depth 1 --jobs 8 backends/vulkan/third-party/Vulkan-Headers backends/vulkan/third-party/VulkanMemoryAllocator backends/vulkan/third-party/volk backends/xnnpack/third-party/FXdiv backends/xnnpack/third-party/cpuinfo backends/xnnpack/third-party/pthreadpool third-party/flatbuffers third-party/flatcc third-party/gflags third-party/googletest third-party/json
git -C "$ET" apply --check "$PWD/patches/nss-shared-io.patch"
git -C "$ET" apply "$PWD/patches/nss-shared-io.patch"
git clone https://github.com/arm/ai-ml-sdk-vgf-library.git .cache/src/vgf-lib-0.11.0
git -C .cache/src/vgf-lib-0.11.0 checkout c808f27f82bc4d299ef50b3cb7a36f7d16672694
git clone https://github.com/google/flatbuffers.git .cache/src/vgf-flatbuffers
git -C .cache/src/vgf-flatbuffers checkout 1c514626e83c20fffa8557e75641848e1e15cd5e
mkdir -p .cache/nss-vgf-schema
flatc --python -o .cache/nss-vgf-schema .cache/src/vgf-lib-0.11.0/schema/vgf.fbs
