# Arm NX Lab — NSS with ExecuTorch on Android

An end-to-end developer example for **Neural Super Sampling (NSS) v1.0.1 High**:
compile Arm's published INT8 QAT checkpoint ahead of time, package the resulting
VGF in an ExecuTorch PTE, and run it on an NX-capable Android device.

The headless application uses an adapted **ExecuTorch `executor_runner`**.
Vulkan preprocessing, ExecuTorch inference, temporal reconstruction and image
output run in one Android process. ADB shell access is sufficient; no APK,
display or root access is required for the normal flow.

```mermaid
flowchart LR
    A[Published NSS QAT checkpoint] --> B[torch.export / VgfPartitioner]
    B --> C[TOSA INT / model-converter]
    C --> D[Fresh VGF inside model.pte]
    D --> E[Android ExecuTorch runner]
    F[Captured color, depth, motion and jitter] --> G[Android Vulkan preprocessing]
    G --> E
    E --> H[Android reconstruction and history]
    H --> I[HDR / PNG / timing outputs]
    I --> J[Host quality scoring and comparison gallery]
```

NSS is temporal renderer reconstruction, not ordinary single-image upscaling.
The example replays real captured renderer inputs and retains history across
frames. Ground-truth images are used only for offline scoring.

## Start here

Follow the **[greenfield setup and run guide](docs/NSS_GREENFIELD_SETUP.md)** for
the ordered commands, including dependencies, pinned downloads, runtime build,
fresh AoT export, device preflight, execution and cleanup.

The qualified host recipe is macOS arm64 with Python 3.12 and Android NDK
30.0.15729638. The target is Android arm64 with Vulkan ML / NX driver support.
An ordinary Vulkan GPU alone is insufficient for the NX backend.

The workflow is:

1. Install pinned Python dependencies and fetch public native sources.
2. Download and verify NSS weights, shader sources and captured inputs.
3. Build the Android runtime and processing shaders.
4. Compile a **new** INT8 VGF/PTE from the checkpoint.
5. Inspect the package locally; select your device explicitly with `ADB_SERIAL`.
6. Run a captured frame, then compare NX INT8 with XNNPACK CPU INT8/FP32 and
   Vulkan FP32/FP16 on identical inputs.
7. Download verified results, score quality and remove only owned staging data.

## Documentation

- [Setup and execution](docs/NSS_GREENFIELD_SETUP.md)
- [Software architecture](docs/NSS_SOFTWARE_ARCHITECTURE.md)
- [Technical contracts, AoT details and measurement boundaries](docs/NSS_TECHNICAL_REFERENCE.md)
- [Repository validation and limitations](docs/VALIDATION.md)
- [Third-party sources and licenses](THIRD_PARTY.md)
- [Contributor and agent instructions](AGENTS.md)

## Repository layout

| Directory | Contents |
|---|---|
| `tools/` | Asset fetching, AoT export, runtime build, ADB orchestration and scoring |
| `native/runtime/nss/` | On-device preprocessing, ExecuTorch integration and reconstruction |
| `native/runtime/patches/` | Checked modification to the pinned VGF runtime |
| `native/third_party/stb/` | Image codec headers, licenses and provenance |
| `models/` | Dependency pins, dataset manifest and documented shader/source patches |
| `tests/` | Workload guard, artifact-integrity and model-interface checks |
| `docs/` | Reproduction guide and technical documentation |

Generated models, downloaded weights/datasets, build trees, logs and device
reports stay in ignored `.cache/` and `artifacts/` directories. The repository
does not distribute model weights, compiled PTEs, proprietary drivers or
internal engineering reports.

## Scope and results

This is a captured-frame command-line example, not a game-engine integration or
a tested Android UI application. Quality evaluation uses one official 100-frame
Bistro sequence. Timing replays a fixed captured frame with its recorded history;
it is not sustained game frame rate. Report `executorch_method_ms` separately
from `processing_ms`, and qualify every new device/driver combination.

The launcher refuses competing workloads and never stops another user's job.
Use a device allocated to you; passing the process check is not a device lock.

Original project code is licensed under **Apache-2.0**. Third-party code, model
weights, shaders and datasets retain their respective licenses; see
[THIRD_PARTY.md](THIRD_PARTY.md).
