"""Report completed frame times from a sustained resident replay."""
import json
from pathlib import Path
import statistics
import sys

for folder in map(Path, sys.argv[1:]):
    report = json.loads((folder / "pipeline.json").read_text())
    frames = report["frames"]
    if not report["shared_device_verified"] or report["boundary_host_copy_bytes_per_frame"]:
        raise SystemExit(f"{folder}: check the GPU sharing configuration")
    active = report["loop_elapsed_ms"] / 1000
    elapsed = (frames[-1]["frame_boot_end_ns"] - frames[0]["frame_boot_start_ns"]) / 1e9
    if active < 30 or abs(active - elapsed) > 0.25:
        raise SystemExit(f"{folder}: repeat this run, active={active:.2f}s elapsed={elapsed:.2f}s")
    values = [f["processing_ms"] for f in frames if f["loop_elapsed_ms"] >= 10000]
    if len(values) < 2:
        raise SystemExit(f"{folder}: insufficient samples")
    p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
    print(f"{folder}  frames={len(values)}  p50={statistics.median(values):.3f} ms  p95={p95:.3f} ms")
