#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package raw published NSS captured inputs; no host image preprocessing."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    assets = ROOT / "artifacts/nss-reference/assets"
    provenance = json.loads((assets.parent / "assets.json").read_text())
    folder = "scenario/assets/960x540_1920x1080/"
    suffix = "__960x540_1920x1080_high_fragment"
    names = {"colour": "in_colour.dds", "depth": "in_depth.dds", "motion": "in_motion.dds",
             "scatter_push": "0_depth_scatter_push_consts" + suffix + ".npy",
             "pre_push": "1_pre_process_push_consts" + suffix + ".npy",
             "post_push": "3_post_process_push_consts" + suffix + ".npy"}
    seed = {"colour": "in_history.dds", "temporal": "in_temporal_tm1-960x544" + suffix + ".dds",
            "derivative": "in_derivative_tm1-960x544" + suffix + ".dds"}
    out = ROOT / "artifacts/nss-sequence-published"
    out.mkdir(exist_ok=True)
    hashes = {}
    for name in sorted(set(names.values()) | set(seed.values())):
        entry = next(x for x in provenance["files"] if x["path"] == folder + name)
        source = assets / folder / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == entry["sha256"]
        shutil.copy2(source, out / name)
        hashes[name] = entry["sha256"]
    # One genuinely captured frame, including its genuine preceding history.
    # Do not duplicate it and label that a real temporal sequence.
    sequence = {"schema_version": 1, "profile": "nss_v1_0_1_high_960x540",
                "source_revision": provenance["model_revision"],
                "scope": "One published captured frame with captured history. Temporal sequence qualification requires additional full-resolution captured frames.",
                "frames": [{**names, "history_seed": seed, "reset": False, "save": True}]}
    path = out / "sequence.json"
    path.write_text(json.dumps(sequence, indent=2) + "\n")
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"status": "raw_captured_inputs_ready", "files": hashes,
                "host_processing": "File copies and manifest serialization only; DDS/NPY decoding, all image processing and PNG encoding run on Android.",
                "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
