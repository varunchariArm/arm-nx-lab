#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Evaluate fresh TOSA on captured INT8 inputs and compare with retained NX outputs.

This isolates neural-core lowering. It does not execute the generated VGF or
qualify Android reconstruction, timing, or a new scene.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from tosa.TosaGraph import TosaGraph
from run_nss_pte import ROOT, sha, verify_package



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--timing-fixture", type=Path, required=True)
    args = parser.parse_args()
    model = verify_package(args.bundle)
    if model.get("origin") != "fresh_checkpoint_aot":
        raise ValueError("Expected a freshly compiled AoT bundle")
    tosa = args.bundle / "aot/output_tag0_TOSA-1.0+INT.tosa"
    if sha(tosa) != model["files"][str(tosa.relative_to(args.bundle))]:
        raise ValueError("TOSA hash mismatch")
    fixtures = {}
    for directory in [args.fixture, args.timing_fixture]:
        fixture = json.loads((directory / "report.json").read_text())
        if (fixture["status"] != "executed_quality_unvalidated" or fixture["device_cleanup"] != "verified"
                or fixture["model"]["source_vgf_sha256"] != "6c3ac39dd496d28d8b0f3bb54cd8314d73ad95cc78f46c825cd0a19ad179b9f5"):
            raise ValueError("Expected verified published-VGF fixture")
        fixtures[directory] = {r["path"]: r["sha256"] for r in fixture["outputs"]}
    graph = TosaGraph.GetRootAs(tosa.read_bytes(), 0)
    block = graph.Regions(0).Blocks(0)
    inputs = [block.Inputs(i).decode() for i in range(block.InputsLength())]
    outputs = [block.Outputs(i).decode() for i in range(block.OutputsLength())]
    if len(inputs) != 1 or len(outputs) != 2:
        raise ValueError("Unexpected TOSA interface")
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "pte_sha256": model["pte_sha256"], "tosa_sha256": sha(tosa),
              "fixture_reports": {str(p / "report.json"): sha(p / "report.json") for p in fixtures},
              "recipe_sha256": sha(__file__), "reference_model_sha256": sha(ROOT / ".venv/bin/tosa_reference_model"),
              "gate": "Both outputs must be bit-exact on all three identical captured inputs.",
              "scope": "Host TOSA versus retained published-VGF Android core outputs. Generated VGF Android execution, reconstructed-image quality and performance remain pending.",
              "device_execution": False, "frames": []}
    def save(): (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save()
    try:
        for name, source, frame in [("sequence-first", args.fixture, 0), ("sequence-last", args.fixture, 99), ("timing-capture", args.timing_fixture, 0)]:
            folder = out / name; folder.mkdir()
            files = {key: source / "frames" / f"frame-{frame:03d}-{key}.i8" for key in ["input", "kpn", "temporal"]}
            for file in files.values():
                if sha(file) != fixtures[source][str(file.relative_to(source))]:
                    raise ValueError("Captured fixture hash mismatch: " + str(file))
            np.save(folder / "input.npy", np.fromfile(files["input"], dtype=np.int8).reshape(1, 544, 960, 12))
            cmd = [str(ROOT / ".venv/bin/tosa_reference_model"), "--tosa_file", str(tosa.resolve()),
                   "--flatbuffer_dir", str(folder), "--output_dir", str(folder),
                   "--ifm_name", inputs[0], "--ifm_file", "input.npy", "--ofm_name", ",".join(outputs),
                   "--ofm_file", "kpn.npy,temporal.npy", "--loglevel", "NONE"]
            start = time.monotonic()
            with (folder / "reference.log").open("w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            row = {"case": name, "fixture": str(source), "frame": frame, "input_sha256": sha(files["input"]), "reference_seconds": time.monotonic() - start, "outputs": {}}
            for key, shape in [("kpn", (1, 136, 240, 36)), ("temporal", (1, 544, 960, 4))]:
                actual = np.load(folder / (key + ".npy"), allow_pickle=False)
                if actual.shape != shape or actual.dtype != np.int8:
                    raise ValueError("Invalid reference output shape/type")
                expected = np.fromfile(files[key], dtype=np.int8).reshape(shape)
                difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
                row["outputs"][key] = {"bit_exact": bool(np.array_equal(actual, expected)),
                    "max_abs_codes": int(difference.max()), "mean_abs_codes": float(difference.mean()),
                    "match_fraction": float((difference == 0).mean()), "published_output_sha256": sha(files[key]),
                    "tosa_output_sha256": sha(folder / (key + ".npy"))}
            report["frames"].append(row); save()
            print(json.dumps(row), flush=True)
            if not all(r["bit_exact"] for r in row["outputs"].values()):
                raise ValueError("Fresh TOSA differs from the retained published NX core outputs")
        report["status"] = "host_core_bit_exact_android_pending"
    except BaseException as error:
        report.update(status="failed", error=str(error)); raise
    finally:
        save()


if __name__ == "__main__": main()
