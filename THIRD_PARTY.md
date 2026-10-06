# Sources and licenses

The repository's original code uses Apache-2.0; this does not relicense its
dependencies, downloaded model assets or generated copies of upstream source.

| Component | Source / pin | License treatment |
|---|---|---|
| ExecuTorch | [pytorch/executorch](https://github.com/pytorch/executorch), `3b60683923245cf472b7323426920e15623ba361`, Python 1.5.1 | BSD-style; generated runner retains the upstream header |
| Arm VGF library | [ai-ml-sdk-vgf-library](https://github.com/arm/ai-ml-sdk-vgf-library), `b21091b9d81efeea582ae9e0c21a4684d7aa8954` | Retain upstream license and notices |
| FlatBuffers | [google/flatbuffers](https://github.com/google/flatbuffers), `1c514626e83c20fffa8557e75641848e1e15cd5e` | Apache-2.0; fetched as a build dependency |
| NSS weights and processing shaders | [Arm/neural-super-sampling](https://huggingface.co/Arm/neural-super-sampling), `a8ed73709fc821f2b50c35455aeb708b9a89c096` | Arm AI Model Community License and accompanying per-file/third-party notices; fetched, not redistributed here |
| Model Gym | [arm/neural-graphics-model-gym](https://github.com/arm/neural-graphics-model-gym), `fc5fdaf6caf0ff179b1be334c61be0503f0a5f81` | Retain upstream license and source notices |
| Captured dataset | [Arm/neural-graphics-dataset](https://huggingface.co/datasets/Arm/neural-graphics-dataset), `927bc07a1ad28f2a59c3d957d6b2f9e0f036fadb` | Follow dataset terms and third-party attribution at source; not redistributed here |
| stb | [nothings/stb](https://github.com/nothings/stb), `2c980bb59875b0d32144a71867fbdebb2f77cd20` | Vendored dual MIT/public-domain headers; license and hashes in `native/third_party/stb/` |

Python dependency versions are recorded in `models/requirements-lock.txt`.
Their respective distributions provide licenses; the version list is not a
hash-locked wheel archive.

The asset fetcher preserves published license files and checks each selected
file against the pinned source revision. Its Model Gym adjustment defers an
unused CUDA/Slang import for the CPU host path; it does not change model math.
The shader build applies the documented input-scale correction to copied source,
preserves notices and records original/adapted hashes in `runtime.json`.

The VGF runtime patch modifies the separately downloaded BSD-licensed ExecuTorch
implementation. The NSS application glue and tools do not change the licenses of
that implementation, the model weights or shader code.
