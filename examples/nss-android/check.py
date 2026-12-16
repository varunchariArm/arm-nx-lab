"""Check a pulled NSS result folder."""
import hashlib
import json
from pathlib import Path
import sys

def check(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)

folder = Path(sys.argv[1])
data = json.loads((folder / "pipeline.json").read_text())
mode = data["execution_mode"]
count = {"separate": 3, "combined": 1, "deferred": 1}[mode]
check(data["backend"] == "VgfBackend" and data["shared_device_verified"], "device")
check(data["boundary_zero_cpu_copy"] and data["boundary_host_copy_bytes_per_frame"] == 0, "CPU copy")
check(data["allocation_mode"] == "registered" and data["allocation_stats"] ==
      dict(application_boundary_bindings=3, owned_boundary_allocations=0, owned_boundary_bytes=0), "allocation")
check(len(data["frames"]) == 3 and all(
    f["frame_submission_count"] == f["frame_wait_count"] == count for f in data["frames"]), "submission count")
expected = (Path(__file__).parent / "expected.sha256").read_text().splitlines()
check(len(expected) == 3, "reference count")
for line in expected:
    digest, name = line.split()
    check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name)
print(f"PASS {mode} | 3/3 HDR matches | {count} submission{'s' if count != 1 else ''}/frame | 0 CPU boundary bytes")
