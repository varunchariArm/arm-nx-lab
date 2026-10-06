# Repository validation

Validated on 6 October 2026, on macOS arm64 with the pinned dependencies in the
greenfield guide. This records source publication checks, not a new phone
performance result.

| Check | Result |
|---|---|
| Public availability of pinned ET, VGF-library and FlatBuffers revisions | Verified |
| NSS asset fetcher / upstream file verification | Passed against pinned source metadata |
| Full-resolution capture size and SHA-256 | Passed using an existing downloaded capture |
| Published VGF reference packaging | Passed |
| Fresh NSS checkpoint → TOSA INT → VGF → PTE | Passed; `fresh_checkpoint_aot`, one `VgfBackend`, no portable operators, INT8 interfaces |
| CPU INT8/FP32 and Vulkan FP32/FP16 exports | Passed |
| Published-frame and 100-frame raw sequence packaging | Passed |
| Android runtime compilation | Passed in a new build directory, including VGF, XNNPACK and Vulkan |
| NSS-adapted ExecuTorch runner | Built as an Android arm64 ELF executable |
| Processing shaders | All five compiled and passed SPIR-V validation |
| Native host contracts and image decoding | Passed; 518,400 captured input pixels matched the independent PNG conversion exactly |
| Fresh package / runtime / sequence inspection | Passed without device access |
| Python test suite after generation/build | 18 tests passed, none skipped |
| Source-only test suite | 11 passed; seven generated-artifact checks explicitly skipped |
| Python compilation and shell syntax | Passed |

The native build used a new CMake/Ninja output tree. Existing pinned source
checkouts, the Python environment and downloaded model/data files were reused;
this was **not an empty-machine installation test**. The existing ET checkout
already contained the exact checked output-memory patch. The instructions also
cover applying that patch to an unmodified checkout.

No phone workload, app installation, driver change or device benchmark was
performed for this repository publication. New model packages retain
`compiled_android_validation_pending`; the new runtime retains
`built_android_execution_pending` until evaluated on a target device.

## Qualification required on your device

Follow the [runbook](NSS_GREENFIELD_SETUP.md) to check device availability, run a
captured frame, and complete the five-backend accuracy/timing comparison. Require
the generated quality gates to pass before describing that run as qualified.
Keep its model/runtime identity, driver information and measurement conditions.

The recipe is currently specific to macOS host paths. Linux/Windows builds, a
renderer-integrated application, sustained thermal/power measurements, additional
independent scenes and an Android UI application are outside this qualification.

CI runs lightweight source tests only. It does not download model weights or
captures, cross-compile the runtime, or claim Android/NX execution coverage.
