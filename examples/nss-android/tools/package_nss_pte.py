# SPDX-License-Identifier: Apache-2.0
import struct, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def graph_contract(data):
    schema = ROOT / ".cache/src/vgf-lib-0.11.0/schema/vgf.fbs"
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
