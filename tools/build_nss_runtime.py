#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the pinned ExecuTorch runner with an in-process Android NSS image flow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from verify_nss_quantization import verify as verify_quantization

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ["0_depth_scatter_init.comp", "0_depth_scatter.comp", "fullscreen_triangle.vert",
           "1_pre_process.frag", "3_post_process.frag"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/nss-runtime")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32:
        parser.error("Use 1..32 jobs")
    et = ROOT / ".cache/src/executorch"
    base = ROOT / "artifacts/runtime-1.5.1"
    build = base / "et-build"
    out = args.output.resolve()
    ndk = Path(os.environ.get("ANDROID_NDK_HOME", str(Path.home() / "Library/Android/sdk/ndk/30.0.15729638")))
    compiler = shutil.which("glslc")
    if not compiler:
        raise RuntimeError("glslc is required")
    provenance = json.loads((base / "runtime.json").read_text())
    assert subprocess.check_output(["git", "-C", str(et), "rev-parse", "HEAD"], text=True).strip() == provenance["sources"]["executorch"]
    patch = ROOT / "native/runtime/patches/vgf-cached-output.patch"
    assert subprocess.check_output(["git", "-C", str(et), "diff", "--no-ext-diff", "HEAD"]) == patch.read_bytes()
    original = et / "examples/portable/executor_runner/executor_runner.cpp"
    source = original.read_text()
    flag_marker = "/// Helper to manage resources for ETDump generation"
    assert source.count(flag_marker) == 1
    source = source.replace(flag_marker, '''#include "et_flow.h"
DEFINE_string(nss_sequence, "", "NSS captured-frame sequence manifest");
DEFINE_string(nss_shaders, "", "Directory of compiled NSS processing shaders");
DEFINE_string(nss_output, "", "New output directory for NSS frames and timings");
DEFINE_bool(nss_benchmark, false, "Disable tracing and per-call log I/O for NSS timing");
DEFINE_string(nss_backend, "VgfBackend", "Expected PTE backend for NSS interface validation");

''' + flag_marker)
    trace_line = "    event_tracer_ptr_ = std::make_shared<executorch::etdump::ETDumpGen>();"
    assert source.count(trace_line) == 1
    source = source.replace(trace_line, "    if (!FLAGS_nss_benchmark) {\n" + trace_line + "\n    }")
    validate_marker = "  if (!configure_vgf_input_dump_flags()) {"
    assert source.count(validate_marker) == 1
    source = source.replace(validate_marker, '''  ET_CHECK_MSG(!FLAGS_nss_benchmark || !FLAGS_nss_sequence.empty(),
               "--nss_benchmark requires --nss_sequence");
''' + validate_marker)
    marker = "  if (FLAGS_server_mode) {\n"
    assert source.count(marker) == 1
    source = source.replace(marker, '''  if (!FLAGS_nss_sequence.empty()) {
    ET_CHECK_MSG(!FLAGS_server_mode && !bundle_io && FLAGS_inputs.empty() &&
                 FLAGS_num_executions == 1 && !FLAGS_nss_shaders.empty() && !FLAGS_nss_output.empty(),
                 "NSS owns frame input/output and iteration; supply its shader/output paths");
    const int result = nx_nss::run(*method, FLAGS_nss_sequence.c_str(), FLAGS_nss_shaders.c_str(), FLAGS_nss_output.c_str(), FLAGS_nss_benchmark, FLAGS_nss_backend.c_str());
    const auto trace_status = FLAGS_nss_benchmark ? Error::Ok : tracer.write_etdump_to_file();
    if (result == 0 && trace_status != Error::Ok) {
      ET_LOG(Error, "NSS execution completed but ETDump writing failed");
      return 1;
    }
    return result;
  }

''' + marker)
    generated = ROOT / ".cache/nss-runner-source/executor_runner.cpp"
    generated.parent.mkdir(parents=True, exist_ok=True)
    if not generated.exists() or generated.read_text() != source:
        generated.write_text(source)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shaders").mkdir(exist_ok=True)
    assets = ROOT / "artifacts/nss-reference/assets"
    asset_manifest = json.loads((assets.parent / "assets.json").read_text())
    shader_hashes = {}
    shader_source = ROOT / ".cache/nss-shader-source"
    shader_source.mkdir(exist_ok=True)
    for entry in asset_manifest["files"]:
        path = Path(entry["path"])
        if path.parent == Path("scenario") and path.suffix in {".h", ".comp", ".frag", ".vert"}:
            assert sha(assets / path) == entry["sha256"], path
            shader_hashes[str(path)] = entry["sha256"]
            shutil.copy2(assets / path, shader_source / path.name)
    quantization = verify_quantization()
    pre_header = shader_source / "1_pre_process_shared.h"
    original_scale = "half2(1.0 / 0.003908163867890835, -128.0)"
    assert pre_header.read_text().count(original_scale) == 1
    pre_header.write_text(pre_header.read_text().replace(original_scale,
                          f"half2(1.0 / {quantization['input_scale']}, -128.0)"))
    report = {"status": "building", "executorch_version": "1.5.1", "base_runtime": provenance,
              "supports_nss_benchmark": True,
              "supports_nss_int8_channels_last": True,
              "backends": ["XnnpackBackend", "VulkanBackend", "VgfBackend"],
              "build_directory":str(build.relative_to(ROOT)),
              "runner_source": str(original.relative_to(ROOT)), "runner_source_sha256": sha(original),
              "adapted_runner_sha256": sha(generated), "vgf_patch_sha256": sha(patch),
              "shader_sources": shader_hashes,
              "compiled_shader_sources": {p.name: sha(p) for p in sorted(shader_source.iterdir()) if p.is_file()},
              "shader_modifications": "Preprocess input scale corrected to checkpoint metadata, confirmed by all 32 quantized first-convolution bias values in the VGF. All other shader arithmetic unchanged.",
              "shader_input_scale": quantization["input_scale"],
              "input_quantization_verification": quantization,
              "shader_patch_sha256": sha(ROOT / "models/nss-input-scale.patch"),
              "recipe_sha256": sha(__file__),
              "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "native/runtime/nss").glob("*"))},
              "cmake_sha256": sha(ROOT / "native/runtime/CMakeLists.txt"),
              "image_codec_sha256": sha(ROOT / "native/runtime/image_codec.cpp"),
              "stb_provenance": json.loads((ROOT / "native/third_party/stb/provenance.json").read_text()),
              "glslc_version": subprocess.check_output([compiler, "--version"], text=True)}
    manifest = out / "runtime.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    try:
        for name in SHADERS:
            command = [compiler, "--target-env=vulkan1.2", "-O", "-I", str(shader_source)]
            if name == "1_pre_process.frag":
                command += ["-DNSS_V1_FULL_RES_LUMA_DERIVATIVE=1", "-DNSS_V1_HALF_RES_LUMA_DERIVATIVE=0"]
            if name == "3_post_process.frag":
                command += ["-DNSS_V1_SHARP_THETA=1"]
            subprocess.run(command + [str(shader_source / name), "-o", str(out / "shaders" / (name + ".spv"))], check=True)
            subprocess.run([str(ndk / "shader-tools/darwin-x86_64/spirv-val"), "--target-env", "vulkan1.2",
                            str(out / "shaders" / (name + ".spv"))], check=True)
        env = dict(os.environ)
        env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
        subprocess.run(["cmake", "-S", str(ROOT / "native/runtime"), "-B", str(build)], check=True, env=env)
        subprocess.run(["cmake", "--build", str(build), "--target", "nss_executor_runner",
                        "--parallel", str(args.jobs)], check=True, env=env)
        shutil.copy2(build / "nss_executor_runner", out / "executor_runner")
        subprocess.run([str(ndk / "toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"),
                        "--strip-all", str(out / "executor_runner")], check=True)
        shutil.copy2(base / "libc++_shared.so", out / "libc++_shared.so")
        files = ["executor_runner", "libc++_shared.so", *["shaders/" + s + ".spv" for s in SHADERS]]
        report.update(status="built_android_execution_pending", files={n: sha(out / n) for n in files})
    except BaseException as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
