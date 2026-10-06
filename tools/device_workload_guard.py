# SPDX-License-Identifier: Apache-2.0
"""Conservative read-only workload gate; never stops another user's process."""
import json
from pathlib import Path
import re
import subprocess
import time


class DeviceBusy(RuntimeError):
    pass


def competing_processes(text):
    blockers = []
    for line in text.splitlines()[1:]:
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        user, pid, ppid, cpu, name, args = fields
        # These are ADB infrastructure or the read-only inspection itself.
        if name in {"adbd", "abb", "ps", "top", "com.android.shell"}:
            continue
        # Persistent Android firmware log services observed in the clean-device
        # baseline. They run as shell but are not user-launched test workloads.
        if ppid == "1" and name in {"gnss_fw_log", "connsyslogger", "mdl_coll", "sap_log", "netdiag"}:
            continue
        known = re.search(r"specperl|runcpu|specv8|slm-ngp|smollm|qwen|llama|"
                          r"executor_runner|nx_.*runner|nx_sequence_probe|gatord|"
                          r"simpleperf|benchmark|stress-ng|\biperf3?\b|scrcpy", name + " " + args, re.I)
        if known or user == "shell":
            blockers.append({"pid": int(pid), "user": user, "name": name, "args": args,
                             "reason": "known competing workload" if known else "other shell process"})
    return blockers


def read_spec_identity(serial, pid):
    """Read an explicitly allowed harness identity; never signal the process."""
    if pid <= 0:
        raise DeviceBusy("Invalid SPEC PID")
    result = subprocess.run(["adb", "-s", serial, "shell", "cat", f"/proc/{pid}/stat"],
                            capture_output=True, text=True, timeout=20)
    try:
        prefix, fields = result.stdout.rsplit(") ", 1)
        actual_pid, name = prefix.split(" (", 1)
        fields = fields.split()
        identity = {"pid": int(actual_pid), "name": name, "state": fields[0],
                    "ppid": int(fields[1]), "start_ticks": int(fields[19]),
                    "cpu_ticks": int(fields[11]) + int(fields[12])}
    except (ValueError, IndexError):
        raise DeviceBusy("Unable to inspect explicitly allowed SPEC harness")
    if result.returncode or identity["pid"] != pid or name != "specperl" or identity["ppid"] != 1 or identity["state"] != "S":
        raise DeviceBusy("Allowed SPEC process must be the sleeping orphaned specperl harness")
    return identity


def check_device_idle(serial, output, *, allowed_idle_spec=None):
    """Fail closed before staging/each batch and invalidate after a busy batch."""
    result = subprocess.run(["adb", "-s", serial, "shell", "ps", "-A", "-o",
                             "USER,PID,PPID,%CPU,NAME,ARGS"], capture_output=True,
                            text=True, timeout=20)
    report = {"checked_unix_ms": int(time.time() * 1000), "serial": serial,
              "command_returncode": result.returncode, "processes": result.stdout,
              "stderr": result.stderr, "blockers": competing_processes(result.stdout),
              "scope": "Blocks known benchmark/profiling/inference processes and other shell processes; ordinary Android services remain. Snapshots cannot guarantee exclusive access between checks."}
    if allowed_idle_spec is not None:
        report["authorized_idle_spec"] = allowed_idle_spec
        pid = allowed_idle_spec["pid"]
        matching = [p for p in report["blockers"] if p["pid"] == pid]
        if matching:
            try:
                current = read_spec_identity(serial, pid)
                children = [line for line in result.stdout.splitlines()[1:]
                            if len(line.split(None, 5)) == 6 and line.split(None, 5)[2] == str(pid)]
                valid = (current["start_ticks"] == allowed_idle_spec["start_ticks"]
                         and matching[0]["user"] == "shell" and matching[0]["name"] == "specperl"
                         and "/specv8/bin/harness/runcpu" in matching[0]["args"] and not children)
                if not valid:
                    raise DeviceBusy("Allowed SPEC harness identity changed or it has worker children")
                report["permitted_processes"] = [{**matching[0], "identity": current,
                    "reason": "User holds device lock and explicitly authorized leaving this idle harness running"}]
                report["blockers"] = [p for p in report["blockers"] if p["pid"] != pid]
            except DeviceBusy as error:
                report["exception_rejected"] = str(error)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = result.stdout.splitlines()
    report["allowed"] = result.returncode == 0 and bool(lines) and "PID" in lines[0]
    report["allowed"] = bool(report["allowed"] and not report["blockers"])
    output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["allowed"]:
        names = ", ".join(f"{p['name']} (PID {p['pid']})" for p in report["blockers"])
        raise DeviceBusy("Device workload gate closed: " + (names or "process inspection failed"))
    return report
