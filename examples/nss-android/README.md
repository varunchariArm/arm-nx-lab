# Neural Super Sampling on Android with ExecuTorch and Arm Mali

This is the [Arm Learning Path companion](https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4192). Use the numbered lessons for the device commands, reference previews and timing exercise. Run all commands here from `examples/nss-android`. The parent repository's original 1.5.1 demo has separate build instructions.

The example compiles the NSS High INT8 checkpoint into a single VGF delegate. The Android runner loads the program, registers three application buffers, and runs preprocessing, inference and reconstruction on one Vulkan device. It supports separate, combined and deferred submission. The host verifies three HDR images and can display tone-mapped comparisons.

## Prepare a fresh checkout

Use macOS on Apple silicon, Python 3.12, Git, Xcode Command Line Tools, CMake 3.24 or newer, Ninja, flatc, glslc and Android NDK 30.0.15729638 in the standard SDK location. Device exercises also require adb and an authorized Android arm64 device with Vulkan 1.3, VK_ARM_tensors and VK_ARM_data_graph.

```bash
bash prepare.sh
python3.12 -m venv .aot
.aot/bin/python -m pip install -r requirements-aot.txt
.aot/bin/python -m pip install --target .cache/nss-python -r models/requirements-nss-host.txt
```

[prepare.sh](prepare.sh) checks out [ExecuTorch 7deb829](https://github.com/pytorch/executorch/tree/7deb8293656234110e9a499ffcf370016e00452e), initializes the required submodules and applies the [experimental extension](patches/nss-shared-io.patch) once. The patch adds external allocation binding and prepared execution to the upstream shared-device runtime. Its interfaces depend on this exact revision. The Python exporter uses ExecuTorch 1.6.0 separately.

## Export and build

Review the [model](https://huggingface.co/Arm/neural-super-sampling), [dataset](https://huggingface.co/datasets/Arm/neural-graphics-dataset) and [Model Gym](https://github.com/arm/neural-graphics-model-gym) terms before downloading. The dataset is about 2.8 GB. Use fresh output directories.

```bash
.aot/bin/python tools/prepare_nss_assets.py
.aot/bin/python tools/fetch_nss_dataset.py
.aot/bin/python tools/prepare_nss_accuracy_sequence.py --frames 3
.aot/bin/python tools/export_fresh.py --output artifacts/export --external-input --external-output
.aot/bin/python tools/build_shaders.py
python3.12 tools/fetch_stb.py
bash scripts/vgf.sh
.cache/nss-dec/venv/bin/python experiments/nss-async/build.py host
.cache/nss-dec/venv/bin/python experiments/nss-async/build.py android
.cache/nss-dec/venv/bin/python experiments/nss-async/package_main.py
(cd artifacts/android && shasum -a 256 -c SHA256SUMS)
```

Check `artifacts/android/host-test.log` and `artifacts/android/inspection.txt`. The inspector should report one direct static VGF instruction with one input and two outputs. Generated files stay in this example's ignored directories.

## Run and interpret

Follow lessons 4–6 using a reserved device and an explicit ADB serial. The [runner](experiments/nss-async/frame_benchmark.cpp) loads the Method and checks device identity. The [frame pipeline](experiments/nss-async/frame_pipeline.cpp) orders GPU work and completion. Zero CPU boundary copies still allow startup uploads, an on-device temporal copy and final readback.

After pulling the lesson's results, run these checks from this directory.

```bash
python3.12 check.py first-deferred
.aot/bin/python preview.py artifacts/android/assets first-deferred
python3.12 measure.py continuous-1 paced-1
```

The checker compares packed HDR files with [reference hashes](expected.sha256). Use the previews for visual inspection. The timing script checks for device suspend and excludes the first ten seconds. Its numbers cover completed frame processing, including the surrounding shaders.

## Licenses

Original example code uses [Apache-2.0](LICENSE). See the accompanying [ExecuTorch](LICENSE-ExecuTorch), [VGF](LICENSE-VGF) and [FlatBuffers](LICENSE-FlatBuffers) notices. The patch modifies BSD-licensed ExecuTorch code. The [stb manifest](native/third_party/stb/provenance.json) pins the headers and their license. External assets remain subject to their publishers' terms.
