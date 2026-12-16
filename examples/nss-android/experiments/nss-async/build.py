#!/usr/bin/env python3
"""Build the local async foundation; never connects to an Android device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "android"))
    parser.add_argument("--source", type=Path, default=root / ".cache/nss-dec/src/executorch")
    parser.add_argument("--ndk", type=Path, default=Path.home() / "Library/Android/sdk/ndk/30.0.15729638")
    parser.add_argument("--vgf", type=Path, default=root / ".cache/nss-dec/vgf-install")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    source = args.source.resolve()
    if not (source / "backends/arm/runtime/VGFSubmission.h").is_file():
        parser.error("source must contain the async foundation patch")
    build = root / f".cache/nss-dec/{args.mode}-build"
    evidence = args.evidence.resolve() if args.evidence else root / "artifacts/android"
    evidence.mkdir(parents=True, exist_ok=True)
    configure = ["cmake", "-S", str(Path(__file__).parent), "-B", str(build), "-G", "Ninja",
                 f"-DNSS_ET_SOURCE={source}", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                 f"-DPython3_EXECUTABLE={root / '.cache/nss-dec/venv/bin/python'}"]
    if args.mode == "host":
        configure += ["-DNSS_ASYNC_HOST_TESTS=ON", "-DNSS_ASYNC_SANITIZE=ON", "-DCMAKE_BUILD_TYPE=Debug"]
        target = "vgf_submission_test vgf_prepared_execution_test vgf_async_smoke"
    else:
        toolchain = args.ndk.resolve() / "build/cmake/android.toolchain.cmake"
        if not toolchain.is_file() or not (args.vgf / "lib/libvgf.a").is_file():
            parser.error("Android NDK toolchain and Android VGF static library are required")
        configure += ["-DNSS_ASYNC_HOST_TESTS=OFF", f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
                      "-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-28",
                      "-DANDROID_STL=c++_shared", "-DCMAKE_BUILD_TYPE=Release",
                      "-DEXECUTORCH_BUILD_VGF=ON", f"-DEXECUTORCH_VGF_ROOT={args.vgf.resolve()}",
                      "-DEXECUTORCH_BUILD_VULKAN=ON", "-DEXECUTORCH_BUILD_XNNPACK=OFF",
                      "-DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF", "-DEXECUTORCH_BUILD_PORTABLE_OPS=OFF",
                      "-DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=ON",
                      "-DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=ON",
                      "-DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON",
                      "-DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON",
                      "-DEXECUTORCH_ENABLE_EVENT_TRACER=OFF", "-DEXECUTORCH_BUILD_DEVTOOLS=OFF",
                      "-DEXECUTORCH_VGF_ZERO_COPY_IO=ON", "-DEXECUTORCH_VGF_IO_STATS=OFF",
                      "-DEXECUTORCH_ENABLE_LOGGING=ON", "-DEXECUTORCH_LOG_LEVEL=Info",
                      "-DFLATCC_ALLOW_WERROR=OFF"]
        target = "vgf_backend vgf_async_smoke nss_async_frame_benchmark vgf_async_qualification"
    commands = [configure, ["cmake", "--build", str(build), "--target", *target.split(), "--parallel", str(args.jobs)]]
    if args.mode == "host":
        commands.append(["ctest", "--test-dir", str(build), "--output-on-failure",
                         "--output-junit", str(evidence / "host-tests.xml")])
    records = []
    for stage, command in zip(("configure", "build", "test"), commands):
        log = evidence / f"{args.mode}-{stage}.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        records.append({"stage": stage, "command": command, "returncode": result.returncode, "log": str(log.relative_to(root))})
        (evidence / f"{args.mode}-commands.json").write_text(json.dumps(records, indent=2) + "\n")
        print(f"{stage}: {'PASS' if result.returncode == 0 else 'FAIL'} — {log.relative_to(root)}", flush=True)
        if result.returncode:
            print("\n".join(log.read_text().splitlines()[-35:]))
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
