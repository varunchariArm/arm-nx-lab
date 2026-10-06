#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate native NSS adapters and SPIR-V interfaces locally; no device use."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image
from verify_nss_quantization import verify as verify_quantization

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "artifacts/nss-host-pipeline-validation"
    out.mkdir(exist_ok=True)
    binary = out / "nss_contract_harness"
    subprocess.run(["clang++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    "-I" + str(ROOT / ".cache/src/executorch/third-party/json/single_include"),
                    str(ROOT / "tests/nss_contract_harness.cpp"), str(ROOT / "native/runtime/image_codec.cpp"),
                    "-o", str(binary)], check=True)
    bundle = ROOT / "artifacts/nss-sequence-published"
    subprocess.run([str(binary), str(bundle / "sequence.json"), str(out)], check=True)
    # Independent NumPy decoding of every real input pixel checks the native
    # packed-float conversion and PNG transfer function, without doing app work.
    packed = np.frombuffer((bundle / "in_colour.dds").read_bytes()[148:], dtype="<u4")
    channels = []
    for shift, mantissa in [(0, 6), (11, 6), (22, 5)]:
        bits = (packed >> shift) & ((1 << (mantissa + 5)) - 1)
        exponent, fraction = (bits >> mantissa).astype(np.int32), bits & ((1 << mantissa) - 1)
        assert np.all(exponent < 31)
        linear = np.where(exponent == 0, np.ldexp(fraction.astype(np.float64), -14 - mantissa),
                          np.ldexp(1 + fraction.astype(np.float64) / (1 << mantissa), exponent - 15))
        channels.append(linear)
    rgb = np.stack(channels, axis=-1).reshape(540, 960, 3)
    push = np.load(next(bundle.glob("1_pre_process_push*.npy"))).tobytes()
    exposure = np.frombuffer(push[128:132], dtype="<f4")[0]
    exposed = rgb * float(exposure)
    mapped = exposed / (1 + exposed)
    expected = np.rint(np.clip(np.where(mapped <= .0031308, mapped * 12.92,
                                       1.055 * np.power(mapped, 1/2.4) - .055), 0, 1) * 255).astype(np.uint8)
    actual = np.array(Image.open(out / "published-input.png"))
    assert np.array_equal(expected, actual), int(np.abs(expected.astype(int) - actual).max())
    ndk = Path(os.environ.get("ANDROID_NDK_HOME", str(Path.home() / "Library/Android/sdk/ndk/30.0.15729638"))) / "shader-tools/darwin-x86_64"
    interfaces = {
        "0_depth_scatter_init.comp": {(0, 0)},
        "0_depth_scatter.comp": {(0, 0), (0, 1), (1, 0)},
        "fullscreen_triangle.vert": set(),
        "1_pre_process.frag": {(0, i) for i in range(7)} | {(1, 0)},
        "3_post_process.frag": {(0, i) for i in range(6)},
    }
    shader_records = {}
    for name, expected_bindings in interfaces.items():
        path = ROOT / "artifacts/nss-runtime/shaders" / (name + ".spv")
        subprocess.run([str(ndk / "spirv-val"), "--target-env", "vulkan1.2", str(path)], check=True)
        text = subprocess.check_output([str(ndk / "spirv-dis"), str(path)], text=True)
        sets = dict(re.findall(r"OpDecorate\s+(%\S+)\s+DescriptorSet\s+(\d+)", text))
        bindings = dict(re.findall(r"OpDecorate\s+(%\S+)\s+Binding\s+(\d+)", text))
        observed = {(int(s), int(bindings[key])) for key, s in sets.items()}
        assert observed == expected_bindings, (name, observed)
        shader_records[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "bindings": sorted(observed),
                                "capabilities": re.findall(r"OpCapability\s+(\w+)", text)}
    report = {"status": "host_contract_and_shader_validation_pass", "real_input_pixels_checked": 960 * 540,
              "display_rgb_bit_exact": True, "history_policy_tests": "seed, continuity, scene reset, missing/conflicting state",
              "input_contract_tests": "DDS formats/extents, NPY sizes, path traversal, finite HDR normal/subnormal decoding",
              "shaders": shader_records, "device_execution": False, "gpu_numerical_validation": False,
              "quality_validated": False, "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    quantization = verify_quantization()
    published = (ROOT / "artifacts/nss-reference/assets/scenario/1_pre_process_shared.h").read_text()
    adapted = (ROOT / ".cache/nss-shader-source/1_pre_process_shared.h").read_text()
    assert adapted == published.replace("half2(1.0 / 0.003908163867890835, -128.0)",
                                         f"half2(1.0 / {quantization['input_scale']}, -128.0)")
    report["input_scale_verification"] = quantization
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
