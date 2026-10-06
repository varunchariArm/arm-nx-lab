#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and verify the pinned public native build dependencies."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "executorch": ("https://github.com/pytorch/executorch.git", "3b60683923245cf472b7323426920e15623ba361"),
    "vgf-lib": ("https://github.com/arm/ai-ml-sdk-vgf-library.git", "b21091b9d81efeea582ae9e0c21a4684d7aa8954"),
    "vgf-flatbuffers": ("https://github.com/google/flatbuffers.git", "1c514626e83c20fffa8557e75641848e1e15cd5e"),
}
SUBMODULES = [
    "backends/vulkan/third-party/Vulkan-Headers",
    "backends/vulkan/third-party/VulkanMemoryAllocator",
    "backends/vulkan/third-party/volk",
    "backends/xnnpack/third-party/XNNPACK", "backends/xnnpack/third-party/FP16",
    "backends/xnnpack/third-party/FXdiv", "backends/xnnpack/third-party/cpuinfo",
    "backends/xnnpack/third-party/pthreadpool", "third-party/flatbuffers",
    "third-party/flatcc", "third-party/gflags", "third-party/pocketfft", "third-party/json",
]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    source_root = ROOT / ".cache/src"
    source_root.mkdir(parents=True, exist_ok=True)
    for name, (url, revision) in SOURCES.items():
        target = source_root / name
        if not target.exists():
            subprocess.run(["git", "clone", "--no-checkout", url, str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", revision], check=True)
        actual = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise RuntimeError(f"{target}: expected {revision}, found {actual}; refusing to overwrite an existing checkout")
        print(f"Verified {name}: {actual}", flush=True)
    subprocess.run(["git", "-C", str(source_root / "executorch"), "submodule", "update",
                    "--init", "--recursive", *SUBMODULES], check=True)


if __name__ == "__main__":
    main()
