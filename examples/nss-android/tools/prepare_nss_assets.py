#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch only pinned NSS v1.0.1 High assets and verify upstream file hashes."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL_REV = "a8ed73709fc821f2b50c35455aeb708b9a89c096"
GYM_REV = "fc5fdaf6caf0ff179b1be334c61be0503f0a5f81"
ASSETS = ROOT / "artifacts/nss-reference/assets"
GYM = ROOT / ".cache/src/neural-graphics-model-gym"


def host_source(name, data):
    """Defer the CUDA-only dependency for upstream's native Torch CPU path."""
    if name != "src/ng_model_gym/core/model/shaders/slang_utils.py":
        return data
    source = data.decode()
    assert source.count("import slangtorch\n") == 1
    assert source.count("from .slang_function_wrapper import convert_slang_wrapped_function\n") == 1
    source = source.replace("import slangtorch\n", "")
    source = source.replace("from .slang_function_wrapper import convert_slang_wrapped_function\n", "")
    marker = "    shader_path = files(shader_dir) / shader_file\n"
    assert source.count(marker) == 1
    source = source.replace(marker, "    # Optional CUDA backend; CPU Torch preprocessing does not need Slang.\n"
                            "    import slangtorch\n"
                            "    from .slang_function_wrapper import convert_slang_wrapped_function\n\n" + marker)
    return source.encode()


def fetch(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()


def git_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def selected(path):
    if path in {"README.md", "LICENSE", "Arm_AI_Model_Community_License_v1_0_PRE-1154.pdf",
                "third_party_licenses_and_copyright_notices.txt"}:
        return True
    if path.startswith("nss_v1_0_1_high_"):
        return True
    return (path.startswith("scenario/") and not any(
        part in path for part in ["_low_fragment", "_mid_fragment", "2_nss-480x270"]))


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    tree_url = f"https://huggingface.co/api/models/Arm/neural-super-sampling/tree/{MODEL_REV}?recursive=true&expand=false"
    tree = json.loads(fetch(tree_url))
    records = []
    for entry in tree:
        name = entry["path"]
        if entry["type"] != "file" or not selected(name):
            continue
        target = ASSETS / name
        assert target.resolve().is_relative_to(ASSETS.resolve())
        url = f"https://huggingface.co/Arm/neural-super-sampling/resolve/{MODEL_REV}/{name}"
        data = target.read_bytes() if target.is_file() else fetch(url)
        digest = hashlib.sha256(data).hexdigest()
        if "lfs" in entry:
            assert digest == entry["lfs"]["oid"], name
        else:
            assert git_sha(data) == entry["oid"], name
        assert len(data) == entry["size"], name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            target.write_bytes(data)
        records.append({"path": name, "bytes": len(data), "sha256": digest, "url": url})
        print("Verified", name, flush=True)

    gym_tree = json.loads(fetch(f"https://api.github.com/repos/arm/neural-graphics-model-gym/git/trees/{GYM_REV}?recursive=1"))
    assert not gym_tree.get("truncated")
    expected = {x["path"]: x["sha"] for x in gym_tree["tree"] if x["type"] == "blob"}
    archive = fetch(f"https://api.github.com/repos/arm/neural-graphics-model-gym/tarball/{GYM_REV}")
    verified = 0
    adjustments = []
    # Extract regular tracked files only, after verifying each upstream Git blob.
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.split("/", 1)[1]
            target = GYM / name
            assert target.resolve().is_relative_to(GYM.resolve()), name
            data = tar.extractfile(member).read()
            assert git_sha(data) == expected[name], name
            original = data
            data = host_source(name, data)
            if data != original:
                adjustments.append({"path": name,
                    "upstream_sha256": hashlib.sha256(original).hexdigest(),
                    "local_sha256": hashlib.sha256(data).hexdigest(),
                    "change": "Defer optional Slang imports until the CUDA shader loader is called; no model arithmetic changes."})
            if target.exists():
                assert target.read_bytes() in (original, data), f"Refusing to overwrite changed source: {name}"
                if target.read_bytes() == original and original != data:
                    target.write_bytes(data)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            verified += 1
    report = {"status": "verified", "model_revision": MODEL_REV, "gym_revision": GYM_REV,
              "gym_source_files_verified": verified, "files": records,
              "host_source_adjustments": adjustments,
              "scope": "Published High reference assets only; no device execution or quality claim."}
    (ASSETS.parent / "assets.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(records)} NSS assets and {verified} Model Gym source files.")


if __name__ == "__main__":
    main()
