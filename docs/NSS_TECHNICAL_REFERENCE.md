# NX Image Lab NSS: technical reference

This document defines the contracts behind the [greenfield runbook](NSS_GREENFIELD_SETUP.md) and [software architecture](NSS_SOFTWARE_ARCHITECTURE.md). The currently qualified path is NSS v1.0.1 High on Android arm64 using ExecuTorch 1.5.1 and a **fresh** VGF compiled from Arm's published INT8 QAT checkpoint. This repository provides the source recipe; qualify generated artifacts on the target hardware before making performance or quality claims.

## Version and provenance contract

| Input | Pinned version or revision | Verification |
| --- | --- | --- |
| ExecuTorch source and Python package | 1.5.1; source `3b60683923245cf472b7323426920e15623ba361` | Exporter, base and NSS runtime manifests |
| PyTorch / TorchAO | 2.14.0 / 0.18.0 | Python requirements and AoT manifest |
| VGF library / model-converter | 0.10.0; VGF library `b21091b9d81efeea582ae9e0c21a4684d7aa8954` | Runtime/source manifests and converter version |
| VGF FlatBuffers source | `1c514626e83c20fffa8557e75641848e1e15cd5e` | Base runtime manifest |
| NSS model assets | Hugging Face revision `a8ed73709fc821f2b50c35455aeb708b9a89c096` | File size, Git/LFS ID and SHA-256 in `assets.json` |
| Model Gym source | `fc5fdaf6caf0ff179b1be334c61be0503f0a5f81` | Git blob audit; one deferred optional CUDA import is recorded |
| Full-resolution capture | Dataset revision `927bc07a1ad28f2a59c3d957d6b2f9e0f036fadb`; SHA-256 `75ba4530e52c292c61919e18150dfc0c316a69dcecc128511cf8c3e3959b4152` | [`models/nss-dataset-full-resolution.json`](../models/nss-dataset-full-resolution.json) and generated receipt |
| Android build | NDK 30.0.15729638 beta2; API 28+, arm64-v8a, `c++_shared` | Runtime manifest and ELF package |

The model file `nss_v1_0_1_high_int8.pt` contains frozen QAT state and observer values. There is **no training, calibration or conversion to FP32** in the NX export path. The published, precompiled NSS VGF is downloaded as an audit source; `tools/export_nss_aot.py` creates a different, newly compiled VGF. Each generated PTE records its own hash and origin.

## Ahead-of-time lowering

1. [`nss_core.py`](../tools/nss_core.py) loads all 278 QAT state entries through a checked mapping between the published checkpoint and the current Model Gym/ET graph. It removes two newly introduced, redundant terminal observers only after verifying their exact graph positions. It audits all 14 convolution weight and bias constants against the published VGF.
2. [`export_nss_aot.py`](../tools/export_nss_aot.py) explicitly encodes each FP32 bias as INT32: `round(bias_fp32 / (input_scale × weight_scale[channel]))`, zero point 0. Every generated array must match the audited published constant hash. This representation permits the TOSA INT partitioner to include the convolutions.
3. `torch.export` captures the fixed-shape core. ExecuTorch's `VgfPartitioner` lowers it to TOSA 1.0 INT; `model-converter` compiles a new VGF. Quantization is moved to the method boundary, so the PTE accepts and returns INT8 tensors directly.
4. The serializer asserts exactly one `VgfBackend` delegate, zero portable operators and the tensor contract below. It writes `model.pte`, `model.vgf`, intermediate TOSA, exported graph text, compatibility proof and `manifest.json`.

If a later ET or model revision breaks any assertion, treat it as a new porting task. Silently falling back to CPU would invalidate the NX demonstration. The optional [`validate_nss_aot.py`](../tools/validate_nss_aot.py) compares TOSA-reference outputs against saved published-VGF Android tensors on three captured inputs; those fixtures are produced by a prior published-VGF run and therefore are **not** a greenfield build prerequisite.

## PTE tensor and quantization contract

| Tensor | Fresh PTE logical shape | Physical byte shape | Type and encoding |
| --- | --- | --- | --- |
| Preprocessed input | `[1,12,544,960]` | `[1,544,960,12]` | INT8, scale `0.003912401385605335`, zero point `-128` |
| KPN coefficients | `[1,36,136,240]` | `[1,136,240,36]` | INT8, scale `0.003937007859349251`, zero point `-127` |
| Temporal parameters | `[1,4,544,960]` | `[1,544,960,4]` | INT8, same output scale/zero point |

The fresh PTE's dimension order is `[0,2,3,1]`, so the physical bytes are channels-last. The older published-VGF package names those dimensions NHWC with order `[0,1,2,3]`; the native adapter accepts both exact representations without a transpose. The input has 544 rows because the compiled graph includes four padding rows beyond the 540-pixel render height. The total INT8 method-boundary payload is 9,530,880 bytes per frame. CPU/Vulkan control PTEs expose float32 NCHW interfaces and move 38,123,520 bytes for the same tensors. [`et_flow.cpp`](../native/runtime/nss/et_flow.cpp) checks metadata before execution and performs only the required boundary conversion for those float controls.

The published preprocessing shader contained a slightly different input scale. [`build_nss_runtime.py`](../tools/build_nss_runtime.py) substitutes the checkpoint value only after [`verify_nss_quantization.py`](../tools/verify_nss_quantization.py) confirms the scale against all 32 first-convolution INT32 bias values in the published VGF. Other shader arithmetic is preserved. This is a separate processing correction, not a new calibration run.

## Device image pipeline and history

The official quality capture provides consecutive frame data: low-resolution scene-linear FP16 color `[3,540,960]`, FP32 depth `[1,540,960]`, FP16 low-resolution motion `[2,540,960]`, jitter, render size, depth parameters and exposure. The 1080p ground truth is retained on the host. [`prepare_nss_accuracy_sequence.py`](../tools/prepare_nss_accuracy_sequence.py) copies the raw inference fields into `capture.bin` and describes offsets and metadata in `sequence.json`. It does not tone-map, resize or normalize images before sending them to Android.

The Android runner loads a frame, packs color and motion, builds shader push constants, and executes depth scatter and preprocessing into the 12-channel INT8 tensor. `Method::execute` computes KPN/temporal parameters. A postprocess shader combines parameters with color, motion and previous state to produce a 1920×1080 scene-linear HDR frame. Color, derivative and temporal histories use ping-pong Vulkan images. Explicit reset clears previous state on the first quality frame; later frames carry history forward after successful reconstruction. The separate fixed-timing capture starts with genuine recorded history, which is restored before every replay. Selected frames also produce PNGs on Android; raw packed HDR output is used for evaluation.

The NSS Vulkan context and ExecuTorch/VGF context do not share GPU buffers directly. The pipeline reads the preprocessing buffer into a host-visible ET input and uploads the model outputs back to its Vulkan context. These transfers and waits are part of the implemented processing cost. Generic `VulkanBackend` is a control implementation of the **neural core**; the app's preprocessing and postprocessing shaders are shared by all five backends. CPU INT8 uses the QAT checkpoint and XNNPACK with reported portable resize operators; CPU FP32/Vulkan FP32/Vulkan FP16 use the original FP32 checkpoint. Thus the controls answer application-backend questions, not a perfectly identical-arithmetic silicon comparison.

The app-side Vulkan initialization in [`vulkan.h`](../native/runtime/nss/vulkan.h) requires one unambiguous physical GPU, Vulkan 1.2+, 144-byte push constants, a graphics+compute queue, `shaderInt16`, `fragmentStoresAndAtomics`, `shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`, and `VK_EXT_custom_border_color` with `customBorderColors`. It checks the required image-format features too. Passing those checks establishes the processing path's prerequisites; a functioning NX/VGF driver is separately established by executing the PTE and observing the expected delegate calls.

## Runtime integration and flags

[`build_nss_runtime.py`](../tools/build_nss_runtime.py) generates a checked adaptation of upstream `executor_runner.cpp`. It adds NSS-specific CLI flags and calls `nx_nss::run` after upstream PTE loading and method setup. The ordinary ExecuTorch `Method::execute` remains the neural invocation, with `VgfBackend` selected by the PTE. A normal captured-frame run enables ETDump and per-call diagnostics. Benchmark mode suppresses EventTracer and per-call logging, then checks the number of VGF execution entries against the number of method calls. The launcher's command also sets `NX_VGF_CACHED_OUTPUT=1`; the output-memory policy is implemented in [`vgf-cached-output.patch`](../native/runtime/patches/vgf-cached-output.patch). Its incremental performance effect was **not isolated** in the NSS comparison.

[`run_nss_pte.py`](../tools/run_nss_pte.py) verifies PTE/runtime/sequence hashes and layout, checks the device workload, creates a UUID-owned staging directory, pushes the runner and inputs, calls the Android executable, downloads outputs, compares SHA-256 with device files, and removes its staging only after verified collection. Its `report.json` distinguishes `preflight_pass`, `executed_quality_unvalidated` and failure. The latter status means inference succeeded and artifacts were collected; image quality is established only by the offline scorer. Reports include the device fingerprint, exact model/runtime hashes and cleanup outcome. If collection fails, inspect the retained directory and report before cleanup.

## Quality and performance protocol

Quality uses the 100-frame full-resolution Bistro test. The scorer decodes the Android R11G11B10 scene-linear HDR output, applies exposure `exp(2)` and Reinhard tone mapping, excludes a four-pixel high-resolution border, then computes RGB PSNR and Rec.709-luma SSIM using an 11×11 Gaussian window (`sigma=1.5`). The first four frames are excluded from steady-state aggregate quality. The spatial baseline is jitter-corrected bicubic. The project gates require mean absolute NX/CPU-INT8 PSNR difference ≤0.1 dB, worst ≤0.3 dB, additional FP32-reference bounds and finite outputs; these are internal demo criteria, not Arm product specifications or dataset-wide qualification.

Performance uses a different single captured frame with recorded history reseeded for each execution. For each backend the first call and five warmups are discarded, followed by 60 synchronous measurements with four configured CPU threads. `executorch_method_ms` surrounds `Method::execute`; it includes delegate work, ET transfers and any portable operators. `processing_ms` also includes device uploads, preprocessing, boundary conversions, output transfers, reconstruction and synchronization. Both exclude initial PTE/shader setup, source-file loading and diagnostic readback/PNG saving. Neither is complete game-renderer frame time or sustained-frame-rate/energy measurement.

The source of truth is each new run's `runs.json`, individual `report.json` files and `summary.json`. Require `accuracy_gate_passed: true` before describing the run as qualified. The report generator also writes a local `index.html` image gallery. Models, device fingerprints, raw captures, logs and run reports remain ignored local artifacts. NX counters and an operation timeline require separate profiling; neither is inferred from latency alone.
