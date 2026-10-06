# SPDX-License-Identifier: Apache-2.0
"""Deletion prerequisite: a successful pull must match device-side hashes."""
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from run_nss_pte import verify_downloads, collect_frames


class ArtifactDownloadTests(unittest.TestCase):
    def test_matching_hashes_record_bytes_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / 'output.bin').write_bytes(b'captured output')
            digest = hashlib.sha256(b'captured output').hexdigest()
            def adb(*args, **kwargs):
                return SimpleNamespace(stdout=digest + '  /remote/output.bin\n')
            self.assertEqual(verify_downloads(adb, '/remote', path, ['output.bin']),
                             [{'path': 'output.bin', 'sha256': digest, 'bytes': 15}])

    def test_corruption_and_missing_device_hash_fail_closed(self):
        for stdout in ['0' * 64 + '  /remote/output.bin\n', '']:
            with self.subTest(stdout=stdout), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                (path / 'output.bin').write_bytes(b'captured output')
                def adb(*args, **kwargs):
                    return SimpleNamespace(stdout=stdout)
                with self.assertRaises(ValueError):
                    verify_downloads(adb, '/remote', path, ['output.bin'])

    def test_missing_local_artifact_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            digest = hashlib.sha256(b'captured output').hexdigest()
            def adb(*args, **kwargs):
                return SimpleNamespace(stdout=digest + '  /remote/output.bin\n')
            with self.assertRaises(FileNotFoundError):
                verify_downloads(adb, '/remote', Path(temp), ['output.bin'])

    def test_collect_reuses_only_byte_verified_device_hash_match(self):
        for corrupt in [False, True]:
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); local = root / 'run'; local.mkdir()
                source = root / 'previous.bin'; source.write_bytes(b'wrong' if corrupt else b'pixels')
                digest = hashlib.sha256(b'pixels').hexdigest(); calls = []
                def adb(*args, **kwargs):
                    calls.append(args)
                    if args[0] == 'pull':
                        Path(args[2]).write_bytes(b'pixels')
                        return SimpleNamespace(stdout='')
                    return SimpleNamespace(stdout=digest + '  /remote/frames/frame-000.bin\n')
                rows = collect_frames(adb, '/remote', local, {digest: source})
                self.assertEqual((local / 'frames/frame-000.bin').read_bytes(), b'pixels')
                self.assertEqual(rows[0]['method'], 'adb_pull' if corrupt else 'retained_local_bytes')
                self.assertEqual(sum(c[0] == 'pull' for c in calls), int(corrupt))

    def test_collect_rejects_paths_outside_frame_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            def adb(*args, **kwargs):
                return SimpleNamespace(stdout='0' * 64 + '  /remote/frames/../outside\n')
            with self.assertRaises(ValueError):
                collect_frames(adb, '/remote', Path(temp), {})

    def test_collect_fails_if_pulled_bytes_disagree(self):
        with tempfile.TemporaryDirectory() as temp:
            def adb(*args, **kwargs):
                if args[0] == 'pull':
                    Path(args[2]).write_bytes(b'corrupt')
                    return SimpleNamespace(stdout='')
                return SimpleNamespace(stdout='0' * 64 + '  /remote/frames/frame-000.bin\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                collect_frames(adb, '/remote', Path(temp), {})


if __name__ == '__main__':
    unittest.main()
