# NSS Image Lab: greenfield setup and end-to-end run

This is a source-to-device runbook for the headless Android demo. It starts with this project's **source tree**, downloads pinned public NSS inputs, compiles a new INT8 VGF and ExecuTorch 1.5.1 PTE, builds an Android `executor_runner`, and evaluates NX against CPU and Vulkan controls. It does not require an APK, display access, root, or a prebuilt project artifact. The Mac builds and scores; Android performs image preprocessing, ExecuTorch inference, temporal reconstruction and image output.

Clone the source and run all commands from its root:

```sh
git clone https://github.com/varunchariArm/arm-nx-lab.git
cd arm-nx-lab
```

Generated artifacts and third-party model/data assets are downloaded or built locally, not committed. The original workspace exercised this flow on NX hardware. The repository validation status is recorded in [VALIDATION.md](VALIDATION.md); validate each new device and driver independently.

## 1. Prerequisites

The tested host was macOS arm64. Install Python 3.12, Git, CMake, Ninja, JDK 17, Android platform tools (`adb`), `flatc`, and a Vulkan SDK `glslc`. Install Android SDK/NDK **30.0.15729638 (r30 beta2)**. The current build scripts use the NDK's `darwin-x86_64` host-tool paths, so Linux/Windows are not yet qualified. The Python requirements include packages distributed through the configured pip index; confirm that your machine can reach that index, GitHub and Hugging Face. Allow substantial disk space for a 2.80 GB dataset, model assets, Android build trees and raw frame outputs.

The Android device needs an arm64 shell reachable through ADB, Vulkan 1.2 or later with the shader features and at least 144 bytes of push constants checked by [`native/runtime/nss/vulkan.h`](../native/runtime/nss/vulkan.h), plus an NX-capable driver for `VgfBackend`. Check actual Vulkan features and NX driver support on your allocated device; version alone is insufficient. No package install permission is needed because the runner is pushed under `/data/local/tmp`.

Set the SDK paths to your installation. The example matches the tested Mac:

```sh
export ANDROID_HOME="$HOME/Library/Android/sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/30.0.15729638"
export JAVA_HOME="/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
python3.12 --version
cmake --version
ninja --version
flatc --version
glslc --version
adb version
test -f "$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake"
test -x "$ANDROID_NDK_HOME/shader-tools/darwin-x86_64/spirv-val"
```

## 2. Pinned host and source dependencies

`models/requirements-lock.txt` records the tested Python package versions; it is a version list, not a hash-locked wheel archive. The NSS Model Gym supplements are isolated so they do not replace the ExecuTorch environment's dependencies.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r models/requirements-lock.txt
.venv/bin/python -m pip install --target .cache/nss-python \
  -r models/requirements-nss-host.txt
.venv/bin/python tools/bootstrap_sources.py
```

The source revisions are checked by the exporter and runtime manifests. Model Gym is fetched, hash-checked and locally adjusted only to defer an unused CUDA/Slang import by the next step. The VGF FlatBuffers source is an Android build dependency; host `flatc` generates Python schema bindings from the pinned VGF schema. The tested host `flatc` was 25.12.19.

Upstream references: [ExecuTorch releases](https://github.com/pytorch/executorch/releases), [NSS model assets](https://huggingface.co/Arm/neural-super-sampling/tree/main), [Neural Graphics Dataset](https://huggingface.co/datasets/Arm/neural-graphics-dataset/tree/main), and [Model Gym](https://github.com/arm/neural-graphics-model-gym). The commands above and the asset fetchers use recorded revisions, rather than the changing `main` branches.

## 3. Download and package pinned model inputs

The model downloader verifies every selected Hugging Face file against its pinned revision, including the published VGF used for a checkpoint-constant audit. The separate dataset downloader streams and verifies the 2,799,377,044-byte full-resolution Bistro capture using the source manifest in [`models/nss-dataset-full-resolution.json`](../models/nss-dataset-full-resolution.json). A failed partial download remains as `.partial` and is never used as a valid capture.

```sh
.venv/bin/python tools/prepare_nss_assets.py
.venv/bin/python tools/fetch_nss_dataset.py
.venv/bin/python tools/package_nss_pte.py
.venv/bin/python tools/prepare_nss_sequence.py
.venv/bin/python tools/prepare_nss_accuracy_sequence.py
.venv/bin/python tools/export_nss_controls.py
```

`package_nss_pte.py` creates a **published-VGF reference package** and generates `.cache/nss-vgf-schema`, which the fresh AoT exporter uses to audit the checkpoint. It is not the final fresh-compiled model. `prepare_nss_sequence.py` packages one published frame and its genuine prior history for repeatable timing. `prepare_nss_accuracy_sequence.py` copies 100 consecutive raw capture frames and metadata into a 692 MB Android input bundle; it does not preprocess images on the Mac. The full-resolution source stays on the host because it includes withheld ground truth used only for scoring.

## 4. Build the Android runtime

Build the combined VGF/XNNPACK/Vulkan base, apply the checked output-memory patch, then adapt the upstream ExecuTorch runner and compile the five NSS shaders:

```sh
tools/build_runtime.sh
git -C .cache/src/executorch apply "$PWD/native/runtime/patches/vgf-cached-output.patch"
.venv/bin/python tools/build_nss_runtime.py --output artifacts/nss-runtime
```

Do not apply the patch twice. The NSS builder requires the entire ET diff to equal that patch and rejects unrelated edits. Rerun the build scripts to resume an interrupted build; CMake/Ninja reuse completed work. Final output is `artifacts/nss-runtime/{executor_runner,libc++_shared.so,shaders/,runtime.json}`. This is an NSS-only CLI build: no APK installation or retired model dependencies.

## 5. Compile a fresh AoT model and inspect the package

```sh
.venv/bin/python tools/export_nss_aot.py \
  --output artifacts/nss-aot
.venv/bin/python tools/run_nss_pte.py --inspect-only \
  --bundle artifacts/nss-aot \
  --runtime artifacts/nss-runtime \
  --sequence artifacts/nss-sequence-published
```

Use a **new** AoT output directory for every export. The exporter strictly maps all QAT state, makes 14 INT32 biases explicit using saved scales, lowers through TOSA 1.0 INT, invokes `model-converter`, and writes a newly compiled VGF inside `model.pte`. Inspect `artifacts/nss-aot/manifest.json`: `origin` must be `fresh_checkpoint_aot`, delegates must be `['VgfBackend']`, portable operators must be empty, and input/output types must be INT8. `--inspect-only` validates hashes, tensor contracts, shader package and captured sequence without touching the phone.

## 6. Connect, preflight and run one real frame

Replace the serial with the address or USB serial of your locked device. `adb connect` is only needed for TCP access. The launcher refuses a device with a competing benchmark or shell process; it does not stop that process. A stale sleeping SPEC harness exception exists but is intentionally omitted from the normal runbook.

```sh
export ADB_SERIAL="YOUR_DEVICE_HOST:ADB_PORT"
adb connect "$ADB_SERIAL"
adb -s "$ADB_SERIAL" get-state
.venv/bin/python tools/run_nss_pte.py --preflight-only \
  --serial "$ADB_SERIAL" \
  --bundle artifacts/nss-aot \
  --runtime artifacts/nss-runtime \
  --sequence artifacts/nss-sequence-published
.venv/bin/python tools/run_nss_pte.py \
  --serial "$ADB_SERIAL" \
  --bundle artifacts/nss-aot \
  --runtime artifacts/nss-runtime \
  --sequence artifacts/nss-sequence-published
```

The second run stages a unique UUID directory under `/data/local/tmp/nx-image-lab`, launches the Android ET runner, and pulls `frame-000-nss.png`, scene-linear HDR and INT8 core outputs. The command prints `Report: .../report.json` under `artifacts/nss-runs/`; check `status: executed_quality_unvalidated`, `backend: VgfBackend`, one VGF execution for the one captured frame, and `device_cleanup: verified`. A successful single frame proves execution, not temporal image quality.

## 7. Qualify accuracy and measure latency

This separately times 60 measured replays of the fixed captured frame on each backend, then evaluates 100 consecutive real capture frames on NX INT8, CPU INT8, CPU FP32, Vulkan FP32 and Vulkan FP16. The 692 MB accuracy capture is staged once with a verified ownership receipt, then copied device-locally for each backend. The output directory may be reused after an interruption only when model/runtime identities match; start with a new name for another experiment.

```sh
.venv/bin/python tools/run_nss_comparison.py \
  --serial "$ADB_SERIAL" \
  --nx-bundle artifacts/nss-aot \
  --runtime artifacts/nss-runtime \
  --phases benchmark \
  --output artifacts/nss-comparison
.venv/bin/python tools/stage_nss_capture.py \
  --serial "$ADB_SERIAL" --receipt artifacts/nss-capture-greenfield.json
export NSS_CAPTURE_REMOTE="$(.venv/bin/python -c 'import json; print(json.load(open("artifacts/nss-capture-greenfield.json"))["remote"] + "/capture.bin")')"
.venv/bin/python tools/run_nss_comparison.py \
  --serial "$ADB_SERIAL" \
  --nx-bundle artifacts/nss-aot \
  --runtime artifacts/nss-runtime \
  --phases accuracy --capture-cache "$NSS_CAPTURE_REMOTE" \
  --output artifacts/nss-comparison
.venv/bin/python tools/stage_nss_capture.py \
  --serial "$ADB_SERIAL" --receipt artifacts/nss-capture-greenfield.json --cleanup
.venv/bin/python tools/summarize_nss_comparison.py \
  --directory artifacts/nss-comparison
```

If an accuracy run fails, keep the capture and its receipt, fix the cause, call `tools/stage_nss_capture.py --receipt artifacts/nss-capture-greenfield.json --serial "$ADB_SERIAL" --verify-existing`, then rerun the accuracy command. Call `--cleanup` only after all child runs have finished and collected their outputs. Read `artifacts/nss-comparison/report.md` and `index.html`. The machine-readable result is `summary.json`; require `accuracy_gate_passed: true` before using the run for the demo. `runs.json` links each Android report. The measured uplift is the CPU INT8 median divided by the NX median for `executorch_method_ms` and `processing_ms`, respectively. A new device/build needs its own measurements; do not assume a performance uplift. The scoring script uses the dataset's 1080p ground truth **after** device execution and never sends that truth into inference.

The first-run path above does not depend on old Android outputs. To perform the additional TOSA-versus-published-VGF bit-exact check, run the published package on the 100-frame accuracy sequence and the one-frame timing capture, then pass those two resulting `artifacts/nss-runs/<UUID>` directories as `--fixture` and `--timing-fixture` to `tools/validate_nss_aot.py`. Both fixture arguments are required; no old run directories are assumed.

## 8. Outputs, cleanup and common failures

All successful runs hash-check downloaded outputs before removing their **owned** staging directories. Failed collection may retain the UUID staging directory; inspect the run report before any manual cleanup. A `preflight-only` call is read-only on the device. The launcher does not install an APK or alter other Android packages.

| Symptom | Check |
| --- | --- |
| Python import, converter or torch version error | Recreate `.venv` from the version list, install isolated Model Gym supplements, confirm `model-converter --version` and the pinned source revisions. |
| `VGF` schema import missing | Run `tools/package_nss_pte.py` after fetching assets; confirm host `flatc` is in `PATH`. |
| Builder rejects ExecuTorch source diff | Start from the exact ET commit, build the base, then apply the cached-output patch exactly once. |
| Shader compilation or `spirv-val` failure | Check `glslc` and the NDK `shader-tools/darwin-x86_64` path; inspect `artifacts/nss-runtime/runtime.json`. |
| Device workload gate closes | Read the `preflight.json` in the new run directory; wait for the device owner or competing workload. |
| Vulkan feature or VGF initialization failure | Confirm actual driver support on that device; the Xiaomi result does not qualify a different GPU/driver. |
| Quality gate fails | Keep the run's raw outputs and `summary.json`; compare shape/layout, input scale, history reset and scene metadata before attributing a difference to NX. |

See [architecture](NSS_SOFTWARE_ARCHITECTURE.md) for component boundaries, [technical reference](NSS_TECHNICAL_REFERENCE.md) for tensor and measurement contracts.

## 9. Local verification

Before downloading any model assets:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Package/runtime integration cases explicitly skip until their generated inputs exist. After export and runtime build, run the command again and validate the native contracts and shader bindings:

```sh
.venv/bin/python tools/validate_nss_pipeline.py
```

This is host validation, not proof of Android execution. The five-backend accuracy comparison in step 7 remains the device qualification gate.
