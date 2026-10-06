#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and verify the pinned full-resolution NSS capture for a fresh workspace."""
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/nss-dataset-full-resolution.json"
RECEIPT = ROOT / "artifacts/nss-reference/dataset-full-resolution.json"


def verify(path, expected):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
            count += len(chunk)
    if count != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"Capture size/hash mismatch: {path}")


def main():
    expected = json.loads(SOURCE.read_text())
    target = ROOT / expected["path"]
    if not target.resolve().is_relative_to((ROOT / "artifacts/nss-reference").resolve()):
        raise ValueError("Capture path escapes the reference asset directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify(target, expected)
        print("Verified existing capture:", target, flush=True)
    else:
        partial = target.with_suffix(target.suffix + ".partial")
        if partial.exists():
            raise FileExistsError(f"Incomplete download exists: {partial}; remove it after inspection to retry")
        try:
            with urllib.request.urlopen(expected["source_url"], timeout=120) as response, partial.open("xb") as output:
                while chunk := response.read(8 * 1024 * 1024):
                    output.write(chunk)
            verify(partial, expected)
            partial.replace(target)
            print("Downloaded and verified capture:", target, flush=True)
        except BaseException:
            # Retain the partial download for inspection; never claim it is a usable capture.
            raise
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    if RECEIPT.exists() and json.loads(RECEIPT.read_text()) != expected:
        raise ValueError(f"Existing dataset receipt differs: {RECEIPT}")
    RECEIPT.write_text(json.dumps(expected, indent=2) + "\n")
    print("Dataset receipt:", RECEIPT, flush=True)


if __name__ == "__main__":
    main()
