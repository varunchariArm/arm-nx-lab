# SPDX-License-Identifier: Apache-2.0
"""Compile the pinned NSS shaders with the exported input quantization scale."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
assets = root / "artifacts/nss-reference"
sources = root / ".cache/shader-source"
output = root / "artifacts/shaders"
sources.mkdir(parents=True, exist_ok=True)
output.mkdir(exist_ok=True)
for entry in json.loads((assets / "assets.json").read_text())["files"]:
    path = Path(entry["path"])
    if path.parent != Path("scenario") or path.suffix not in {".h", ".vert", ".comp", ".frag"}:
        continue
    file = assets / "assets" / path
    if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Unexpected content in {path}")
    shutil.copyfile(file, sources / path.name)

manifest = json.loads((root / "artifacts/export/manifest.json").read_text())
scale = manifest["qparams"]["inputs"][0]["scale"]
header = sources / "1_pre_process_shared.h"
text = header.read_text()
old = "half2(1.0 / 0.003908163867890835, -128.0)"
if text.count(old) != 1 or scale != 0.003912401385605335:
    raise ValueError("Unexpected shader or input scale")
header.write_text(text.replace(old, f"half2(1.0 / {scale}, -128.0)"))
validator = Path.home() / "Library/Android/sdk/ndk/30.0.15729638/shader-tools/darwin-x86_64/spirv-val"
for name, flags in {
    "0_depth_scatter_init.comp": [],
    "0_depth_scatter.comp": [],
    "fullscreen_triangle.vert": [],
    "1_pre_process.frag": ["-DNSS_V1_FULL_RES_LUMA_DERIVATIVE=1", "-DNSS_V1_HALF_RES_LUMA_DERIVATIVE=0"],
    "3_post_process.frag": ["-DNSS_V1_SHARP_THETA=1"],
}.items():
    dest = output / (name + ".spv")
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-O", "-I", sources,
                    *flags, sources / name, "-o", dest], check=True)
    subprocess.run([validator, "--target-env", "vulkan1.2", dest], check=True)
    print("Validated", dest.name)
