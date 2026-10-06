# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
import contextlib
import io
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from device_workload_guard import competing_processes, DeviceBusy, check_device_idle


class WorkloadGuardTests(unittest.TestCase):
    def test_idle_android_services_and_adb_allowed(self):
        self.assertEqual(competing_processes('USER PID PPID %CPU NAME ARGS\n'
            'root 1 0 0.0 init init\nsystem 2079 1 1.1 surfaceflinger surfaceflinger\n'
            'shell 12 1 0.0 adbd adbd\nshell 7766 1747 0.0 com.android.shell com.android.shell\n'
            'shell 14 12 0.0 ps ps -A -o USER,PID,PPID,%CPU,NAME,ARGS\n'),[])

    def test_idle_benchmark_harness_still_blocks(self):
        found=competing_processes('USER PID PPID %CPU NAME ARGS\n'
            'shell 339 1 0.0 specperl specperl /data/local/tmp/wa_spec/specv8/bin/harness/runcpu --delay=60\n')
        self.assertEqual(found[0]['pid'],339)

    def test_other_shell_work_and_non_shell_profiler_block(self):
        found=competing_processes('USER PID PPID %CPU NAME ARGS\n'
            'shell 8071 8070 92.5 gzip gzip\nroot 60 1 0.0 gatord gatord --app foo\n')
        self.assertEqual([x['name'] for x in found],['gzip','gatord'])

    def test_vendor_services_do_not_look_like_iperf(self):
        self.assertEqual(competing_processes('USER PID PPID %CPU NAME ARGS\n'
            'root 2013 1 0.0 vendor.xiaomi.hardware.uniperf-service vendor.xiaomi.hardware.uniperf-service\n'
            'shell 2113 1 0.0 gnss_fw_log gnss_fw_log\n'),[])

    def test_explicit_spec_exception_is_narrow(self):
        header='USER PID PPID %CPU NAME ARGS\n'
        harness='shell 339 1 0.0 specperl specperl /data/local/tmp/wa_spec/specv8/bin/harness/runcpu\n'
        for label,state,start,extra,allowed in [
            ('approved sleeping harness','S',123,'',True),
            ('reused PID','S',456,'',False),
            ('running harness','R',123,'',False),
            ('worker child','S',123,'shell 400 339 90.0 ntest ntest\n',False),
            ('unrelated workload','S',123,'shell 500 1 80.0 executor_runner executor_runner\n',False),
            ('harness exited','S',123,None,True),
        ]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp:
                fields=['0']*20;fields[0]=state;fields[1]='1';fields[19]=str(start)
                ps=header+(harness+extra if extra is not None else '')
                replies=[SimpleNamespace(returncode=0,stdout=ps,stderr=''),
                         SimpleNamespace(returncode=0,stdout='339 (specperl) '+' '.join(fields),stderr='')]
                output=Path(temp)/'gate.json'
                with patch('device_workload_guard.subprocess.run',side_effect=replies):
                    if allowed:
                        check_device_idle('phone',output,allowed_idle_spec={'pid':339,'start_ticks':123})
                    else:
                        with self.assertRaises(DeviceBusy):
                            check_device_idle('phone',output,allowed_idle_spec={'pid':339,'start_ticks':123})
                self.assertEqual(json.loads(output.read_text())['allowed'],allowed)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "artifacts/nss-runtime/runtime.json").is_file(), "Build NSS runtime and packages for integration checks")
    def test_nss_executor_launcher_stops_before_staging(self):
        import run_nss_pte
        project = run_nss_pte.ROOT
        for label, ps in [
            ('SPEC active', 'USER PID PPID %CPU NAME ARGS\n'
             'shell 339 1 0.0 specperl specperl /data/local/tmp/wa_spec/specv8/bin/harness/runcpu\n'),
            ('unreadable process list', ''),
        ]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp, \
                 patch.object(run_nss_pte, 'ROOT', Path(temp)), \
                 patch.object(run_nss_pte.subprocess, 'run', return_value=SimpleNamespace(
                     returncode=0, stdout=ps, stderr='')) as external, \
                 patch.object(sys, 'argv', ['run_nss_pte.py', '--serial', 'test-device', '--synthetic-smoke',
                     '--bundle', str(project / 'artifacts/nss-pte'),
                     '--runtime', str(project / 'artifacts/nss-runtime')]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_nss_pte.main(), 1)
                # Exercise the real package/runtime verification and gate. The
                # only permitted device command is read-only process inspection.
                external.assert_called_once()
                self.assertEqual(external.call_args.args[0], ['adb', '-s',
                    'test-device', 'shell', 'ps', '-A', '-o',
                    'USER,PID,PPID,%CPU,NAME,ARGS'])
                report = json.loads(next(Path(temp).rglob('report.json')).read_text())
                self.assertEqual(report['status'], 'skipped_busy')
                self.assertFalse(report['device_created'])
                self.assertEqual(list(Path(temp).rglob('input.i8')), [])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "artifacts/nss-runtime/runtime.json").is_file(), "Build NSS runtime and packages for integration checks")
    def test_nss_image_launcher_stops_before_staging(self):
        import run_nss_pte
        project = run_nss_pte.ROOT
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(run_nss_pte, 'ROOT', Path(temp)), \
             patch.object(run_nss_pte.subprocess, 'run', return_value=SimpleNamespace(
                 returncode=0, stdout='USER PID PPID %CPU NAME ARGS\n'
                 'shell 339 1 0.0 specperl specperl /data/local/tmp/wa_spec/specv8/bin/harness/runcpu\n',
                 stderr='')) as external, \
             patch.object(sys, 'argv', ['run_nss_pte.py', '--serial', 'test-device',
                 '--sequence', str(project / 'artifacts/nss-sequence-published'),
                 '--bundle', str(project / 'artifacts/nss-pte'),
                 '--runtime', str(project / 'artifacts/nss-runtime')]), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_nss_pte.main(), 1)
            external.assert_called_once()
            self.assertEqual(external.call_args.args[0][3:5], ['shell', 'ps'])
            report = json.loads(next(Path(temp).rglob('report.json')).read_text())
            self.assertEqual(report['status'], 'skipped_busy')
            self.assertFalse(report['device_created'])
            self.assertIn('Vulkan preprocessing', report['scope'])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "artifacts/nss-runtime/runtime.json").is_file(), "Build NSS runtime and packages for integration checks")
    def test_nss_authorized_harness_does_not_allow_workers(self):
        import run_nss_pte
        project = run_nss_pte.ROOT
        fields = ['0'] * 20
        fields[0], fields[1], fields[19] = 'S', '1', '123'
        stat = SimpleNamespace(returncode=0, stdout='339 (specperl) ' + ' '.join(fields), stderr='')
        for worker in [False, True]:
            ps = ('USER PID PPID %CPU NAME ARGS\n'
                  'shell 339 1 0.0 specperl specperl /data/local/tmp/wa_spec/specv8/bin/harness/runcpu\n')
            if worker:
                ps += 'shell 400 339 99.0 ntest ntest\n'
            with self.subTest(worker=worker), tempfile.TemporaryDirectory() as temp, \
                 patch.object(run_nss_pte, 'ROOT', Path(temp)), \
                 patch.object(run_nss_pte.subprocess, 'run', side_effect=[stat,
                     SimpleNamespace(returncode=0, stdout=ps, stderr=''), stat]) as external, \
                 patch.object(sys, 'argv', ['run_nss_pte.py', '--serial', 'test-device', '--preflight-only',
                     '--allow-idle-spec-pid', '339', '--bundle', str(project / 'artifacts/nss-pte'),
                     '--runtime', str(project / 'artifacts/nss-runtime')]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_nss_pte.main(), 1 if worker else 0)
                self.assertEqual(external.call_count, 3)
                report = json.loads(next(Path(temp).rglob('report.json')).read_text())
                self.assertFalse(report['device_created'])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "artifacts/nss-runtime/runtime.json").is_file(), "Build NSS runtime and packages for integration checks")
    def test_nss_fixed_capture_replay_reseeds_history(self):
        import run_nss_pte
        source = {'frames': [{'history_seed': {'colour': 'history.dds'}, 'save': True}]}
        replay = run_nss_pte.benchmark_sequence(source, 3, 20)
        self.assertEqual(len(replay['frames']), 24)
        self.assertEqual([i for i, f in enumerate(replay['frames']) if f['save']], [0, 23])
        self.assertTrue(all(f['history_seed'] == source['frames'][0]['history_seed'] for f in replay['frames']))
        replay['frames'][1]['history_seed']['colour'] = 'changed'
        self.assertEqual(source['frames'][0]['history_seed']['colour'], 'history.dds')
        self.assertEqual(replay['frames'][0]['history_seed']['colour'], 'history.dds')
        with self.assertRaises(ValueError):
            run_nss_pte.benchmark_sequence({'frames': [{'reset': True}]}, 3, 20)


if __name__=='__main__':unittest.main()
