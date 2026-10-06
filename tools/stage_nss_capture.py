#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage one owned, hash-verified NSS capture for repeated accuracy runs."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
import uuid

from device_workload_guard import check_device_idle, read_spec_identity
from run_nss_pte import ROOT, sha, verify_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--serial", default=os.environ.get("ADB_SERIAL"))
    parser.add_argument("--allow-idle-spec-pid", type=int)
    parser.add_argument("--cleanup", action="store_true", help="Call only after child runs have collected their outputs")
    parser.add_argument("--verify-existing", action="store_true", help="Verify a retained ready cache before retrying accuracy runs")
    args = parser.parse_args()
    if not args.serial:
        parser.error("Pass --serial or set ADB_SERIAL to your allocated device")
    path = args.receipt
    def adb(*parts, timeout=45, check=True):
        return subprocess.run(["adb", "-s", args.serial, *parts], capture_output=True, text=True, timeout=timeout, check=check)
    def save(): path.write_text(json.dumps(report, indent=2) + "\n")
    if args.cleanup or args.verify_existing:
        report = json.loads(path.read_text())
        remote = report["remote"]
        if report["serial"] != args.serial or not re.fullmatch(r"/data/local/tmp/nx-image-lab/nss-capture-[0-9a-f-]{36}", remote):
            raise ValueError("Invalid cache ownership receipt")
        if args.verify_existing:
            expected = sha(ROOT / "artifacts/nss-sequence-accuracy/capture.bin")
            if report["status"] != "ready" or report["sha256"] != expected:
                raise ValueError("Retained cache is not ready or differs from the capture")
            allowed = read_spec_identity(args.serial, args.allow_idle_spec_pid) if args.allow_idle_spec_pid else None
            check_device_idle(args.serial, path.with_suffix(".reuse-preflight.json"), allowed_idle_spec=allowed)
            if adb("shell", "sha256sum", remote + "/capture.bin", timeout=120).stdout.split()[0] != expected:
                raise ValueError("Retained device capture hash mismatch")
            print("Verified retained capture:", remote + "/capture.bin", flush=True)
            return
        adb("shell", "rm", "-rf", remote)
        adb("shell", "test", "!", "-e", remote)
        adb("shell", "rmdir", "/data/local/tmp/nx-image-lab", check=False)
        report.update(status="cleaned", cleaned_unix=time.time()); save(); return
    if path.exists():
        raise ValueError("Capture receipt already exists; recover/clean it before staging another cache")
    bundle = ROOT / "artifacts/nss-sequence-accuracy"
    manifest, _, _ = verify_sequence(bundle)
    source = bundle / "capture.bin"
    expected = manifest["files"]["capture.bin"]
    remote = "/data/local/tmp/nx-image-lab/nss-capture-" + str(uuid.uuid4())
    report = {"status": "preflight", "created_unix": time.time(), "serial": args.serial,
              "remote": remote, "source": str(source), "sha256": expected, "bytes": source.stat().st_size,
              "device_created": False, "recipe_sha256": sha(__file__)}
    path.parent.mkdir(parents=True, exist_ok=True); save()
    try:
        allowed = read_spec_identity(args.serial, args.allow_idle_spec_pid) if args.allow_idle_spec_pid else None
        check_device_idle(args.serial, path.with_suffix(".preflight.json"), allowed_idle_spec=allowed)
        adb("shell", "test", "!", "-e", remote)
        adb("shell", "mkdir", "-p", remote)
        report.update(status="transferring", device_created=True); save()
        print("Staging capture once:", remote, flush=True)
        # Independent sync streams reduce stop-and-wait overhead on remote ADB.
        # Only transport bytes are split; concatenation must reproduce the
        # original capture hash before the file can reach an Android run.
        with tempfile.TemporaryDirectory(prefix="nss-transfer-", dir=ROOT / ".cache") as temp:
            chunks = []
            with source.open("rb") as stream:
                size = (source.stat().st_size + 7) // 8
                for index in range(8):
                    chunk = Path(temp) / f"part-{index:03d}"
                    chunk.write_bytes(stream.read(size)); chunks.append(chunk)
            report["transfer"] = {"streams": 4, "chunks": len(chunks), "completed": []}; save()
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {pool.submit(adb, "push", "-z", "zstd", str(c), remote + "/" + c.name, timeout=3600): c for c in chunks}
                for future in as_completed(futures):
                    chunk = futures[future]; future.result()
                    report["transfer"]["completed"].append(chunk.name); save()
                    print(f"Transferred {len(report['transfer']['completed'])}/8 capture chunks", flush=True)
            names = [remote + "/" + c.name for c in chunks]
            adb("shell", "-T", "cat " + " ".join(map(shlex.quote, names)) + " > " + shlex.quote(remote + "/capture.bin"), timeout=120)
            adb("shell", "rm", *names)
        if adb("shell", "sha256sum", remote + "/capture.bin", timeout=120).stdout.split()[0] != expected:
            raise ValueError("Staged capture hash mismatch")
        check_device_idle(args.serial, path.with_suffix(".after-transfer.json"), allowed_idle_spec=allowed)
        report.update(status="ready", verified_unix=time.time()); save()
        print("Capture ready:", remote + "/capture.bin", flush=True)
    except BaseException as error:
        report.update(status="failed", error=str(error))
        if report["device_created"]:
            try:
                adb("shell", "rm", "-rf", remote)
                adb("shell", "test", "!", "-e", remote)
                adb("shell", "rmdir", "/data/local/tmp/nx-image-lab", check=False)
                report["device_cleanup"] = "verified"
            except Exception as cleanup:
                report["device_cleanup"] = str(cleanup)
        save(); raise


if __name__ == "__main__": main()
