#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package the exact published NSS VGF graph in an ExecuTorch 1.5.1 PTE.

This preserves the trained graph byte-for-byte. It is a precompiled-graph
integration path, not a fresh PyTorch/QAT lowering or a CPU implementation.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import subprocess
import sys
from typing import Tuple

import torch
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.lowered_backend_module import LoweredBackendModule
from executorch.exir.schema import ScalarType

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "artifacts/nss-reference/assets"
OUT = ROOT / "artifacts/nss-pte"
GRAPH = ASSETS / "scenario/assets/960x540_1920x1080/2_nss-960x540-v1_0_1.vgf"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def graph_contract(data):
    schema = ROOT / ".cache/src/vgf-lib/schema/vgf.fbs"
    generated = ROOT / ".cache/nss-vgf-schema"
    generated.mkdir(parents=True, exist_ok=True)
    subprocess.run(["flatc", "--python", "-o", str(generated), str(schema)], check=True)
    sys.path.insert(0, str(generated))
    from VGF.ModelSequenceTable import ModelSequenceTable
    from VGF.ModelResourceTable import ModelResourceTable
    assert data[:4] == b"VGF1" and len(data) >= 128
    so, ss = struct.unpack_from("<QQ", data, 32)
    mo, ms = struct.unpack_from("<QQ", data, 48)
    assert so + ss <= len(data) and mo + ms <= len(data)
    seq = ModelSequenceTable.GetRootAs(data[so:so + ss], 0)
    mrt = ModelResourceTable.GetRootAs(data[mo:mo + ms], 0)
    assert seq.SegmentsLength() == 1
    result = {}
    for direction in ["Inputs", "Outputs"]:
        tensors = []
        for index in range(getattr(seq, direction + "Length")()):
            binding = getattr(seq, direction)(index)
            resource = mrt.MrtEntry(binding.MrtIndex())
            assert resource.VkFormat() == 14, "Expected VK_FORMAT_R8_SINT"
            description = resource.Description()
            assert description.StridesLength() == 0, "Explicit-stride VGF requires separate handling"
            tensors.append({"shape": description.ShapeAsNumpy().tolist(), "dtype": "int8",
                            "dim_order": [0, 1, 2, 3], "binding": binding.Binding()})
        result[direction.lower()] = tensors
    assert [x["binding"] for x in result["inputs"]] == [0]
    assert [x["binding"] for x in result["outputs"]] == [1, 2]
    return result


def main():
    assert importlib.metadata.version("executorch") == "1.5.1"
    assets = json.loads((ASSETS.parent / "assets.json").read_text())
    entry = next(x for x in assets["files"] if x["path"] == str(GRAPH.relative_to(ASSETS)))
    payload = GRAPH.read_bytes()
    assert digest(payload) == entry["sha256"]
    contract = graph_contract(payload)
    shapes = [tuple(x["shape"]) for x in contract["outputs"]]

    @torch.library.custom_op("nx_nss::published_high_vgf", mutates_args=())
    def published_core(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError("This contract has no CPU kernel; execute its VGF-backed PTE on Android.")

    @published_core.register_fake
    def infer_shapes(x):
        return tuple(x.new_empty(shape) for shape in shapes)

    class Contract(torch.nn.Module):
        def forward(self, x):
            return published_core(x)

    sample = torch.empty(contract["inputs"][0]["shape"], dtype=torch.int8)
    exported = torch.export.export(Contract(), (sample,), strict=True)
    edge = to_edge(exported, compile_config=EdgeCompileConfig(_check_ir_validity=False))
    lowered = LoweredBackendModule(edge.exported_program(), "VgfBackend", payload, [])
    binary = lowered.buffer()
    program = deserialize_pte_binary(binary).program
    assert len(program.execution_plan) == 1
    plan = program.execution_plan[0]
    assert [d.id for d in plan.delegates] == ["VgfBackend"] and not plan.operators
    assert bytes(program.backend_delegate_data[plan.delegates[0].processed.index].data) == payload
    for kind in ["inputs", "outputs"]:
        assert len(getattr(plan, kind)) == len(contract[kind])
        for idx, expected in zip(getattr(plan, kind), contract[kind]):
            t = plan.values[idx].val
            assert t.scalar_type == ScalarType.CHAR and list(t.sizes) == expected["shape"]
            assert list(t.dim_order) == expected["dim_order"]
    OUT.mkdir(exist_ok=True)
    (OUT / "model.pte").write_bytes(binary)
    report = {"status": "serialized_device_validation_pending", "executorch_version": "1.5.1",
              "torch_version": torch.__version__, "source_vgf_sha256": digest(payload),
              "pte_sha256": digest(binary), "source_revision": assets["model_revision"],
              "contract": contract, "delegates": ["VgfBackend"], "operators": [],
              "embedded_vgf_byte_identical": True,
              "quantization": json.loads((ASSETS / "nss_v1_0_1_high_int8_metadata.json").read_text()),
              "scope": "Published precompiled INT8 VGF packaged using ET 1.5.1. No new quantization or model conversion; no CPU fallback. Device correctness remains untested.",
              "recipe_sha256": digest(Path(__file__).read_bytes())}
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
