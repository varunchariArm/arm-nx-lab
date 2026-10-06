# SPDX-License-Identifier: Apache-2.0
"""Exercise real PTE ABI checks, including old/new NX layouts and GPU controls."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_nss_pte import ROOT, verify_package


@unittest.skipUnless((ROOT / "artifacts/nss-aot/model.pte").is_file(), "Generate NSS AoT and controls for package integration checks")
class PackageLayoutTests(unittest.TestCase):
    def test_retained_and_fresh_packages(self):
        paths = [ROOT / "artifacts/nss-pte", ROOT / "artifacts/nss-aot",
                 *[ROOT / "artifacts/nss-controls" / c for c in ["cpu_int8", "cpu_fp32", "vulkan_fp32", "vulkan_fp16"]]]
        for path in paths:
            with self.subTest(bundle=path):
                verify_package(path)

    def test_rejects_misdeclared_storage_and_spatial_dimensions(self):
        source = ROOT / "artifacts/nss-aot"
        for mutation in ["contiguous_nchw", "wrong_height", "wrong_dtype", "mixed_layout"]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                shutil.copy2(source / "model.pte", path / "model.pte")
                manifest = json.loads((source / "manifest.json").read_text())
                tensor = manifest["contract"]["inputs"][0]
                if mutation == "contiguous_nchw": tensor["dim_order"] = [0, 1, 2, 3]
                elif mutation == "wrong_height": tensor["shape"][2] = 540
                elif mutation == "wrong_dtype": tensor["dtype"] = "float32"
                else:
                    tensor["shape"] = [1, 544, 960, 12]
                    tensor["dim_order"] = [0, 1, 2, 3]
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Unsupported NSS"):
                    verify_package(path)

    def test_rejects_vgf_provenance_mismatch(self):
        source = ROOT / "artifacts/nss-pte"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            shutil.copy2(source / "model.pte", path / "model.pte")
            manifest = json.loads((source / "manifest.json").read_text())
            manifest["source_vgf_sha256"] = "0" * 64
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Embedded VGF"):
                verify_package(path)


if __name__ == "__main__": unittest.main()
