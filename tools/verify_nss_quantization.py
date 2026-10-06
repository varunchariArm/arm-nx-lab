#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Identify the fixed VGF's input scale using its actual quantized bias bytes."""
import hashlib
import json
from pathlib import Path
import struct

import torch

ROOT = Path(__file__).resolve().parents[1]


def verify():
    assets = ROOT / "artifacts/nss-reference/assets"
    manifest = json.loads((assets.parent / "assets.json").read_text())
    names = ["nss_v1_0_1_high_int8.pt", "nss_v1_0_1_high_int8_metadata.json", "nss_v1_0_1_high_int8.vgf",
             "scenario/assets/960x540_1920x1080/2_nss-960x540-v1_0_1.vgf"]
    hashes = {}
    for name in names:
        expected = next(e["sha256"] for e in manifest["files"] if e["path"] == name)
        hashes[name] = hashlib.sha256((assets / name).read_bytes()).hexdigest()
        assert hashes[name] == expected, name
    state = torch.load(assets / names[0], weights_only=True, map_location="cpu")["model_state_dict"]
    metadata = json.loads((assets / names[1]).read_text())
    scale = metadata["inputs"]["_PreprocessTensor"]["SINT"]["scale"]
    assert float(state["autoencoder.activation_post_process_0.scale"].item()) == scale
    assert state["autoencoder.activation_post_process_0.zero_point"].item() == -128
    bias = state["autoencoder._param_constant1"]
    weights_scale = state["autoencoder.activation_post_process_1.scale"]
    assert bias.shape == weights_scale.shape == (32,)
    graphs = [(assets / n).read_bytes() for n in names[2:]]
    constants = []
    for graph in graphs:
        assert graph[:4] == b"VGF1"
        offset, size = struct.unpack_from("<QQ", graph, 64)
        assert offset + size == len(graph)
        constants.append(graph[offset:offset + size])
    assert constants[0] == constants[1], "Shaped/unshaped graphs have different constants"
    comparisons = []
    for candidate in [scale, 0.003908163867890835]:
        qbias = torch.round(bias / (weights_scale * candidate)).to(torch.int32).numpy().astype("<i4").tobytes()
        offset = constants[1].find(qbias)
        comparisons.append({"input_scale": candidate, "bias_channels": 32, "quantized_bias_sha256": hashlib.sha256(qbias).hexdigest(),
                            "offset_in_constant_section": offset, "exact_match": offset >= 0})
    assert comparisons[0]["exact_match"] and not comparisons[1]["exact_match"]
    report = {"status": "input_scale_identified_from_graph_constants", "input_scale": scale, "zero_point": -128,
              "method": "Match round(fp32_bias / (input_scale * per_channel_weight_scale)) for all 32 first-convolution channels against the VGF constant section.",
              "evidence": comparisons, "source_sha256": hashes,
              "shaped_and_unshaped_constants_byte_identical": True,
              "constants_sha256": hashlib.sha256(constants[1]).hexdigest(),
              "scope": "Identifies the compiled input scale; does not qualify complete shader arithmetic, INT8 quality, or device inference."}
    (assets.parent / "input-quantization-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
