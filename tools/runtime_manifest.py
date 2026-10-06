#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record the native runtime's build inputs and distributable binary hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

et, vgf, fb, ndk, out = map(Path, sys.argv[1:])
root = Path(__file__).resolve().parents[1]

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def commit(p):
    return subprocess.check_output(["git", "-C", str(p), "rev-parse", "HEAD"], text=True).strip()

data = {
    "schema_version": 1,
    "executorch_version": (et / "version.txt").read_text().strip(),
    "sources": {"executorch": commit(et), "vgf_library": commit(vgf), "vgf_flatbuffers": commit(fb)},
    "target": "Android arm64-v8a, API 28+, c++_shared",
    "ndk": (ndk / "source.properties").read_text(),
    "backends": ["VgfBackend", "XnnpackBackend", "VulkanBackend"],
    "generic_vulkan_backend": True,
    "etdump": True,
    "modifications": "External CMake wrapper builds CLI targets; executor_runner logs to stderr; nx_benchmark_runner uses Module.forward with no EventTracer and suppresses per-call log I/O.",
    "benchmark": {"executable": "nx_benchmark_runner", "event_tracer": False,
                  "timestamp_queries": False, "timing": "synchronous Module.forward"},
    "files": {name: sha(out / name) for name in ["executor_runner", "nx_benchmark_runner", "libc++_shared.so"]},
    "build_recipe": {name: sha(root / name) for name in ["tools/build_runtime.sh", "native/runtime/CMakeLists.txt", "native/runtime/runner_logging.cpp", "native/runtime/benchmark_runner.cpp"]},
}
(out / "runtime.json").write_text(json.dumps(data, indent=2) + "\n")
