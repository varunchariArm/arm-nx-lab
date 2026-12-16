#!/usr/bin/env python3
"""Compile published NSS High QAT weights to a fresh VGF-backed ExecuTorch PTE.

Uses an isolated ET 1.6.0 / torch 2.15.0 / Model Converter 0.11.0 environment. It never copies a published VGF
into the output. Published VGF constants are used only to audit QAT loading.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import time
import sys

import torch
from nss_core import ASSETS, INPUT_SCALE, OUTPUT_SCALE, ROOT, core, sha


def attribute(module, name):
    value = module
    for part in name.split("."):
        value = getattr(value, part)
    return value


def explicit_bias_encoding(model, proof):
    """Make the published INT32 convolution-bias encoding explicit for TOSA.

    The older QAT checkpoint stores FP32 bias parameters. ET 1.5 INT-only
    partitioning requires bias DQ nodes. Derive scale = input_scale*weight_scale
    and round once, exactly as in the published VGF constant audit.
    """
    model = copy.deepcopy(model)
    graph = model.graph
    rows = []
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != torch.ops.aten.conv2d.default:
            continue
        inp, weight, bias = node.args[:3]
        assert inp.target == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        assert weight.target == torch.ops.quantized_decomposed.dequantize_per_channel.default
        assert bias.op == "get_attr" and weight.args[1].op == "get_attr"
        assert weight.args[3] == 0 and weight.args[6] == torch.int8
        fp_bias = attribute(model, bias.target).detach()
        scales = attribute(model, weight.args[1].target).detach() * inp.args[1]
        assert scales.shape == fp_bias.shape and torch.all(scales > 0)
        rounded = torch.round(fp_bias / scales)
        assert torch.isfinite(rounded).all()
        assert rounded.min() >= -(2**31) and rounded.max() < 2**31
        integer = rounded.to(torch.int32)
        names = [f"_nx_bias_{len(rows)}_{suffix}" for suffix in ("int32", "scale", "zp")]
        for name, tensor in zip(names, [integer, scales, torch.zeros_like(integer, dtype=torch.int64)]):
            model.register_buffer(name, tensor.contiguous())
        with graph.inserting_before(node):
            args = [graph.get_attr(name) for name in names]
            dequant = graph.call_function(torch.ops.quantized_decomposed.dequantize_per_channel.default,
                args=(*args, 0, -(2**31), 2**31-1, torch.int32))
        node.args = (*node.args[:2], dequant, *node.args[3:])
        rows.append({"bias": bias.target, "scale_rule": "input scale * per-channel weight scale",
                     "int32_sha256": hashlib.sha256(integer.numpy().astype("<i4").tobytes()).hexdigest(),
                     "max_abs_rounding_error": float((integer * scales - fp_bias).abs().max())})
    assert len(rows) == 14, f"Expected 14 convolutions, found {len(rows)}"
    graph.eliminate_dead_code();graph.lint();model.recompile()
    assert [r["int32_sha256"] for r in rows] == [r["bias_sha256"] for r in proof]
    return model, rows


def inspect(binary):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import ScalarType
    program = deserialize_pte_binary(binary).program
    assert len(program.execution_plan) == 1
    plan = program.execution_plan[0]
    assert plan.name == "forward"
    contract = {"delegates": [d.id for d in plan.delegates], "operators": [o.name for o in plan.operators]}
    for direction in ["inputs", "outputs"]:
        contract[direction] = []
        for i in getattr(plan, direction):
            tensor = plan.values[i].val
            assert tensor.scalar_type == ScalarType.CHAR
            contract[direction].append({"dtype": "int8", "shape": list(tensor.sizes), "dim_order": list(tensor.dim_order)})
    assert contract["delegates"] == ["VgfBackend"] and not contract["operators"], contract
    payload = bytes(program.backend_delegate_data[plan.delegates[0].processed.index].data)
    return contract, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/export")
    parser.add_argument("--external-input", action="store_true", help="Leave input storage to the caller for borrowed-host NSS I/O")
    parser.add_argument("--external-output", action="store_true", help="Leave both output allocations to the caller")
    args = parser.parse_args()
    out = args.output.resolve();out.mkdir(parents=True, exist_ok=False)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    logging.basicConfig(level=logging.INFO)
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e
    from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner
    from executorch.exir import to_edge_transform_and_lower, ExecutorchBackendConfig
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.quantize_io_pass import quantize_input, quantize_output
    import executorch.kernels.quantized
    assert importlib.metadata.version("executorch") == "1.6.0"
    source_pins = {"executorch_wheel": "1.6.0",
                   "neural-graphics-model-gym": "fc5fdaf6caf0ff179b1be334c61be0503f0a5f81"}
    assert importlib.metadata.version("ai_ml_sdk_model_converter")=="0.11.0"
    assert torch.__version__.split("+")[0]=="2.15.0"
    assets_manifest = json.loads((ASSETS.parent / "assets.json").read_text())
    assert assets_manifest["gym_revision"] == source_pins["neural-graphics-model-gym"]
    gym = ROOT / ".cache/src/neural-graphics-model-gym"
    torch.set_num_threads(4)
    started = time.monotonic()
    report = {"status": "compiling", "executorch_version": "1.6.0", "torch_version": torch.__version__,
              "origin": "fresh_checkpoint_aot", "checkpoint_sha256": sha(ASSETS / "nss_v1_0_1_high_int8.pt"),
              "source_revision": json.loads((ASSETS.parent / "assets.json").read_text())["model_revision"],
              "source_pins": source_pins,
              "external_input": args.external_input, "external_output": args.external_output,
              "assets_manifest_sha256": sha(ASSETS.parent / "assets.json"),
              "gym_python_source_sha256": {str(p.relative_to(gym)): sha(p) for p in sorted((gym / "src").rglob("*.py"))},
              "torchao_version": importlib.metadata.version("torchao"),
              "scope": "Published frozen QAT checkpoint -> torch.export -> TOSA INT -> model-converter -> VGF -> ET PTE. No training or calibration. Android validation pending."}
    manifest = out / "manifest.json"
    def save(): manifest.write_text(json.dumps(report, indent=2) + "\n")
    save()
    try:
        print("Load and audit published QAT state", flush=True)
        proof_path = out / "qat-compatibility.json"
        reference = convert_pt2e(core("qat", proof_output=proof_path))
        proof = json.loads(proof_path.read_text())["compiled_constants"]
        model, bias_rows = explicit_bias_encoding(reference, proof)
        report["bias_encoding"] = bias_rows
        sample = torch.zeros(1,12,544,960).contiguous(memory_format=torch.channels_last)
        ep = torch.export.export(model, (sample,), strict=True)
        torch.export.save(ep, out / "reference.pt2")
        (out / "export-code.txt").write_text(ep.module().code)
        spec = VgfCompileSpec("TOSA-1.0+INT")
        intermediates = out / "aot";intermediates.mkdir()
        spec.dump_intermediate_artifacts_to(str(intermediates))
        print("Compile fresh TOSA and VGF", flush=True)
        edge = to_edge_transform_and_lower(ep, partitioner=[VgfPartitioner(spec)])
        program = edge.exported_program()
        (out / "lowered-code.txt").write_text(program.module().code)
        def qdict(q):
            scale,zp,lo,hi,dtype=q
            return {"scale":float(scale),"zero_point":int(zp),"qmin":int(lo),"qmax":int(hi),"dtype":str(dtype)}
        qparams = {"inputs": [qdict(quantize_input(program, 0))],
                   "outputs": [qdict(quantize_output(program, i)) for i in range(2)]}
        assert qparams["inputs"] == [{"scale": INPUT_SCALE, "zero_point": -128, "qmin": -128, "qmax": 127, "dtype": "torch.int8"}]
        assert qparams["outputs"] == [{"scale": OUTPUT_SCALE, "zero_point": -127, "qmin": -127, "qmax": 127, "dtype": "torch.int8"}] * 2
        program.graph_module.graph.eliminate_dead_code();program.graph_module.recompile()
        binary = edge.to_executorch(config=ExecutorchBackendConfig(
            extract_delegate_segments=False,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=not args.external_input, alloc_graph_output=not args.external_output))).buffer
        from executorch.exir._serialize._program import deserialize_pte_binary
        plan = deserialize_pte_binary(binary).program.execution_plan[0]
        assert all((plan.values[i].val.allocation_info is None) == args.external_input for i in plan.inputs)
        assert all((plan.values[i].val.allocation_info is None) == args.external_output for i in plan.outputs)
        contract, payload = inspect(binary)
        from package_nss_pte import graph_contract
        physical = graph_contract(payload)
        for kind in ["inputs", "outputs"]:
            for logical, actual in zip(contract[kind], physical[kind], strict=True):
                assert logical["dim_order"] == [0, 2, 3, 1]
                assert [logical["shape"][i] for i in logical["dim_order"]] == actual["shape"]
                assert actual["dtype"] == "int8" and actual["dim_order"] == [0, 1, 2, 3]
        (out / "model.pte").write_bytes(binary);(out / "model.vgf").write_bytes(payload)
        report.update(status="compiled_android_validation_pending", contract=contract, vgf_contract=physical, qparams=qparams,
                      pte_sha256=sha(out / "model.pte"), source_vgf_sha256=sha(out / "model.vgf"),
                      delegates=contract["delegates"], operators=contract["operators"],
                      quantization=json.loads((ASSETS / "nss_v1_0_1_high_int8_metadata.json").read_text()),
                      converter_version=subprocess.check_output([str(Path(sys.executable).parent / "model-converter"),"--version"], text=True).strip(),
                      recipe_sha256=sha(__file__), core_recipe_sha256=sha(ROOT / "tools/nss_core.py"),
                      compilation_seconds=time.monotonic()-started)
        report["files"] = {str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file() and p != manifest}
        print(json.dumps({"status":report["status"],"contract":contract,"seconds":report["compilation_seconds"]}),flush=True)
    except BaseException as e:
        report.update(status="failed", error=str(e));raise
    finally: save()


if __name__ == "__main__": main()
