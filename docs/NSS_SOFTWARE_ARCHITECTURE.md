# NX Image Lab NSS: software architecture

NX Image Lab is a headless Android command-line application for Neural Super Sampling (NSS) v1.0.1 High. Its neural core runs as an ExecuTorch 1.5.1 `.pte` with a single VGF delegate on NX. The application uses Vulkan shaders for image preprocessing and temporal reconstruction in the **same Android process** as the ExecuTorch method. A Mac controls builds, device transfer and offline evaluation through ADB. The user needs shell access, not a screen or APK install permission.

## System boundary

![NSS host build paths, Android components and temporal history flow](images/nss-architecture.svg)

The model predicts **KPN reconstruction coefficients and temporal parameters**, not a finished RGB picture. This is why the demonstration needs renderer captures with color, depth, motion, jitter, exposure and history. A standalone photograph cannot be fed through this full NSS flow. The host packages raw input bytes; device code in [`native/runtime/nss/`](../native/runtime/nss/) owns decode, packing, shader push constants, history and image output. Ground truth remains on the Mac and is read only by the scorer.

## Components and ownership

| Component | Main files | Responsibility |
| --- | --- | --- |
| Source and asset acquisition | [`prepare_nss_assets.py`](../tools/prepare_nss_assets.py), [`fetch_nss_dataset.py`](../tools/fetch_nss_dataset.py) | Fetch fixed Hugging Face/GitHub revisions; validate sizes and hashes; isolate the optional Model Gym import adjustment. |
| Model compatibility and AoT | [`nss_core.py`](../tools/nss_core.py), [`export_nss_aot.py`](../tools/export_nss_aot.py) | Strict QAT state mapping, INT32 bias audit, `torch.export`, TOSA INT lowering, new VGF/PTE and manifest. |
| Control model exports | [`export_nss_controls.py`](../tools/export_nss_controls.py) | Export XNNPACK CPU INT8/FP32 and generic Vulkan FP32/FP16 comparison packages. |
| Native runtime build | [`build_runtime.sh`](../tools/build_runtime.sh), [`build_nss_runtime.py`](../tools/build_nss_runtime.py) | Cross-compile ET/VGF/XNNPACK/Vulkan, adapt the upstream runner and compile the five published processing shaders. |
| Device orchestration | [`run_nss_pte.py`](../tools/run_nss_pte.py), [`device_workload_guard.py`](../tools/device_workload_guard.py) | Verify package contracts, check workloads, stage a UUID-owned directory, launch ET, verify downloads, remove owned staging. |
| In-process application | [`et_flow.cpp`](../native/runtime/nss/et_flow.cpp), [`pipeline.cpp`](../native/runtime/nss/pipeline.cpp) | Validate tensor metadata; call ET `Method::execute`; run Vulkan passes and history; produce HDR/PNG and timings. |
| Qualification | [`run_nss_comparison.py`](../tools/run_nss_comparison.py), [`summarize_nss_comparison.py`](../tools/summarize_nss_comparison.py) | Run five backends on identical captures; compute quality gates and timing ratios; build report/gallery. |

`nss_executor_runner` is built from an adapted copy of the pinned upstream `examples/portable/executor_runner/executor_runner.cpp`. The adaptation adds `--nss_sequence`, `--nss_shaders`, `--nss_output`, `--nss_backend` and benchmark mode, then enters the NSS pipeline after the standard PTE load and method setup. It retains the upstream method invocation, VGF backend registration and ETDump path for non-benchmark runs. The separate [`vgf-cached-output.patch`](../native/runtime/patches/vgf-cached-output.patch) is a checked ET runtime allocation policy change; it is not NSS model code. The effective runner source and patch hashes are recorded in `runtime.json`.

## Runtime frame lifecycle

![Per-frame interactions between the runner, application Vulkan context, ExecuTorch and NX](images/nss-frame-lifecycle.svg)

The application Vulkan context and ET/VGF's device context are separate. Their current boundary uses host-visible tensor bytes, so uploads/readbacks and synchronization contribute to `processing_ms`. There is no direct image-buffer interoperability yet. CPU and generic Vulkan controls enter through the same application shaders but use float NCHW PTE interfaces; the adapter converts between those interfaces and the common INT8 shader boundary. These costs are included in processing time and are outside `Method::execute` time.

On the 100-frame quality sequence, frame zero explicitly clears previous color, derivative and temporal state; subsequent frames advance history only after a successful reconstruction. The fixed-input benchmark uses a different, published captured frame and restores its recorded history on each iteration. It must not be described as a 60-frame temporal video benchmark.

## Deployment and data products

The deployable unit is a set of Android-compatible files: `model.pte`, `executor_runner`, `libc++_shared.so`, compiled SPIR-V shaders and a captured input bundle. The Python launcher pushes these to `/data/local/tmp/nx-image-lab/nss-<UUID>/`, runs the executable with `LD_LIBRARY_PATH` pointing at that directory, and retrieves verified results. There is no Android package registration or UI. Each run emits an immutable host `artifacts/nss-runs/<UUID>/report.json` with model/runtime hashes, device fingerprint, workload checks, command, collection details and cleanup status.

The AoT model manifest records checkpoint and source revisions, bias/quantization audits, PTE/VGF hashes and tensor contracts. The runtime manifest records source patch, shader source/binary and executable hashes. `runs.json` links all ten backend/phase runs, while `summary.json` contains per-frame metrics, gates and timing ratios. The [greenfield guide](NSS_GREENFIELD_SETUP.md) gives the creation order; the [technical reference](NSS_TECHNICAL_REFERENCE.md) defines the contracts and metric boundaries.

## Engineering limits

Reproduction needs its own device quality and latency results. This capture-based flow does not establish renderer-integrated frame time, sustained thermals/energy, or quality generalization to new scenes. Model Gym uses different processing numerics; Android/reference parity should be assessed independently of NX/CPU equivalence. The current application/ET boundary uses host-visible bytes, not direct Vulkan-buffer sharing.
