# SPDX-License-Identifier: Apache-2.0
"""Pinned NSS cores and an audited compatibility mapping for published QAT state.

No calibration or training is performed. Observer identities are mapped by their
position in the convolution/upsample/concat graph, not tensor shape matching.
"""
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".cache/nss-python"), str(ROOT / ".cache/src/neural-graphics-model-gym/src")]
import torch
from ng_model_gym.usecases.nss.model.model_v1 import NSSV1Model
from validate_nss_reference import params

ASSETS = ROOT / "artifacts/nss-reference/assets"
INPUT_SCALE = 0.003912401385605335
OUTPUT_SCALE = 0.003937007859349251
# Execution order from the pinned AutoEncoderV1.forward; KPN precedes decoder 1.
LAYERS = [*(f"conv2d_{i}" for i in range(9)), "kpn_params", "conv2d_9", "conv2d_10", "conv2d_11", "temporal_params_out_conv"]
INPUT_OBSERVERS = [0, 3, 6, 9, 12, 15, 18, 22, 26, 29, 34, 38, 41, 45]
WEIGHT_OBSERVERS = [1, 4, 7, 10, 13, 16, 19, 23, 27, 30, 35, 39, 42, 46]
# Newer export lifts all parameters before activations and therefore renumbers
# observers. Old numbering also reserves unused slots for unquantized biases.
OBSERVER_MAP = dict(enumerate([0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19,
                              21, 22, 23, 25, 26, 27, 29, 30, 32, 33, 34, 35,
                              37, 38, 39, 41, 42, 44, 45, 46, 48, 49]))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(quantized):
    name = "nss_v1_0_1_high_" + ("int8" if quantized else "fp32") + ".pt"
    manifest = json.loads((ASSETS.parent / "assets.json").read_text())
    expected = next(x["sha256"] for x in manifest["files"] if x["path"] == name)
    assert sha(ASSETS / name) == expected
    return torch.load(ASSETS / name, weights_only=True, map_location="cpu")["model_state_dict"]


def verify_constants(state):
    graph = ASSETS / "scenario/assets/960x540_1920x1080/2_nss-960x540-v1_0_1.vgf"
    raw = graph.read_bytes()
    assert sha(graph) == "6c3ac39dd496d28d8b0f3bb54cd8314d73ad95cc78f46c825cd0a19ad179b9f5"
    offset, size = struct.unpack_from("<QQ", raw, 64)
    constants = raw[offset:offset + size]
    sys.path.insert(0, str(ROOT / ".cache/nss-vgf-schema"))
    from VGF.ModuleTable import ModuleTable
    from VGF.SPIRV import SPIRV
    mo, ms = struct.unpack_from("<QQ", raw, 16)
    modules = ModuleTable.GetRootAs(raw[mo:mo+ms], 0)
    assert modules.ModulesLength() == 1
    table = modules.Modules(0).Code()
    spv = SPIRV(); spv.Init(table.Bytes, table.Pos)
    words = spv.WordsAsNumpy().tolist()
    assert words[0] == 0x07230203
    scalars, composites = {}, {}
    index = 5
    while index < len(words):
        count, opcode = words[index] >> 16, words[index] & 65535
        assert count > 0 and index + count <= len(words)
        operands = words[index+1:index+count]
        if opcode == 43 and len(operands) == 3:  # OpConstant
            scalars[operands[1]] = operands[2]
        if opcode == 44 and all(x in scalars for x in operands[2:]):  # OpConstantComposite
            composites[operands[1]] = struct.pack('<'+'I'*len(operands[2:]), *(scalars[x] for x in operands[2:]))
        index += count
    rows = []
    for index, (name, iq, wq) in enumerate(zip(LAYERS, INPUT_OBSERVERS, WEIGHT_OBSERVERS)):
        prefix = "autoencoder."
        weight = state[prefix + f"_param_constant{index*2}"]
        bias = state[prefix + f"_param_constant{index*2+1}"]
        scale = state[prefix + f"activation_post_process_{wq}.scale"]
        input_scale = state[prefix + f"activation_post_process_{iq}.scale"].item()
        assert torch.count_nonzero(state[prefix + f"activation_post_process_{wq}.zero_point"]) == 0
        qw = torch.round(weight / scale[:, None, None, None]).clamp(-127,127).to(torch.int8)
        wb = qw.permute(0,2,3,1).contiguous().numpy().tobytes()
        qb = torch.round(bias / (scale * input_scale)).to(torch.int32).numpy().astype("<i4").tobytes()
        wp, bp = constants.find(wb), constants.find(qb)
        inline_bias = next((i for i, value in composites.items() if value == qb), None)
        assert wp >= 0 and (bp >= 0 or inline_bias is not None), (name, "weight", wp, "bias", bp)
        rows.append({"layer":name, "input_observer":iq, "weight_observer":wq,
                     "weight_constant_offset":wp, "bias_constant_offset":bp,
                     "bias_spirv_composite_id":inline_bias,
                     "weight_sha256":hashlib.sha256(wb).hexdigest(), "bias_sha256":hashlib.sha256(qb).hexdigest()})
    # Shared concatenation and resize domains must preserve checkpoint scales.
    for group in [(21,22),(12,25,26),(29,34),(6,37,38),(44,45)]:
        for field in ["scale","zero_point"]:
            values=[state[f"autoencoder.activation_post_process_{i}.{field}"] for i in group]
            assert all(torch.equal(values[0],v) for v in values)
    return rows


def core(variant="qat", *, proof_output=None):
    model = NSSV1Model(params()).eval()
    if variant == "original_fp32":
        model.load_state_dict(checkpoint(False), strict=True)
        return model.autoencoder
    state = checkpoint(True)
    proof = verify_constants(state)
    if variant == "qat_weights_fp32":
        remapped = {}
        for index, name in enumerate(LAYERS):
            for j, suffix in enumerate(["weight", "bias"]):
                remapped[f"autoencoder.{name}.conv2d.{suffix}"] = state[f"autoencoder._param_constant{2*index+j}"]
        model.load_state_dict(remapped, strict=True)
        return model.autoencoder
    assert variant == "qat"
    model.quantize_modules((torch.zeros(1,12,32,32),))
    graph = model.autoencoder
    # ET 1.5 adds general output observers after the existing fixed sigmoid
    # observers. The released QAT graph ends at the fixed observers. Remove only
    # these two identity-domain duplicates, checking their exact graph position.
    removed = []
    for extra, previous in [(36,23),(37,35)]:
        name=f"activation_post_process_{extra}"
        node=next(n for n in graph.graph.nodes if n.op=="call_module" and n.target==name)
        assert node.args[0].op=="call_module" and node.args[0].target==f"activation_post_process_{previous}"
        assert len(node.users)==1 and next(iter(node.users)).op=="output"
        node.replace_all_uses_with(node.args[0]);graph.graph.erase_node(node)
        delattr(graph,name);removed.append(name)
    graph.graph.lint();graph.recompile()
    convs=[n for n in graph.graph.nodes if n.op=="call_function" and n.target==torch.ops.aten.conv2d.default]
    assert len(convs)==14
    for i,node in enumerate(convs):
        weight=node.args[1]
        assert weight.op=="call_module" and OBSERVER_MAP[int(weight.target.rsplit('_',1)[1])]==WEIGHT_OBSERVERS[i]
        assert weight.args[0].op=="get_attr" and weight.args[0].target==LAYERS[i]+".conv2d.weight"
        inp=node.args[0]
        assert inp.op=="call_module" and OBSERVER_MAP[int(inp.target.rsplit('_',1)[1])]==INPUT_OBSERVERS[i]
    mapped={};used=set();mapping={}
    for key in graph.state_dict():
        if key.startswith("activation_post_process_"):
            prefix, suffix = key.split(".",1)
            source=f"autoencoder.activation_post_process_{OBSERVER_MAP[int(prefix.rsplit('_',1)[1])]}.{suffix}"
        else:
            name, suffix=key.split(".conv2d.")
            source=f"autoencoder._param_constant{2*LAYERS.index(name)+(suffix=='bias')}"
        mapped[key]=state[source];used.add(source);mapping[key]=source
    assert used==set(state), (set(state)-used, used-set(state))
    graph.load_state_dict(mapped,strict=True)
    # Preserve loaded scale/zero-point buffers: never recalibrate on test data.
    model._eval()
    output=Path(proof_output) if proof_output is not None else ASSETS.parent/"qat-compatibility.json"
    output.write_text(json.dumps({"status":"strict_loaded_with_all_checkpoint_state_consumed",
        "checkpoint_sha256":sha(ASSETS/"nss_v1_0_1_high_int8.pt"), "mapping":mapping,
        "removed_new_output_observers":removed,"compiled_constants":proof,
        "graph_code":graph.code,"recipe_sha256":sha(__file__),
        "scope":"All 14 quantized convolution weights and biases match published VGF constants. No calibration or training. Numerical output comparison remains required."},indent=2)+'\n')
    return graph
