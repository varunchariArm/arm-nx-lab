#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run NSS through Android ExecuTorch executor_runner.

Supports core checks, device-side Vulkan pre/postprocessing, and fixed-input
timing. A separate evaluator qualifies image quality from collected outputs.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import uuid

import numpy as np

from device_workload_guard import DeviceBusy, check_device_idle, read_spec_identity

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_downloads(adb, remote, local, names):
    """Verify collected outputs against device hashes before deleting staging."""
    command = "sha256sum " + " ".join(shlex.quote(remote + "/" + name) for name in names)
    result = adb("shell", "-T", command, timeout=120)
    expected = {}
    for line in result.stdout.splitlines():
        digest, path = line.split(None, 1)
        expected[path.strip()] = digest
    records = []
    for name in names:
        actual = sha(local / name)
        if expected.get(remote + "/" + name) != actual:
            raise ValueError("Downloaded artifact hash mismatch: " + name)
        records.append({"path": name, "sha256": actual, "bytes": (local / name).stat().st_size})
    return records


def retained_output_index():
    """Index immutable prior outputs by content hash; validate bytes before reuse."""
    index = {}
    root = ROOT / "artifacts/nss-runs"
    for path in root.glob("*/report.json"):
        report = json.loads(path.read_text())
        if report.get("status") != "executed_quality_unvalidated":
            continue
        for item in report.get("outputs", []):
            source = path.parent / item["path"]
            if source.resolve().is_relative_to(root.resolve()) and source.is_file():
                index.setdefault(item["sha256"], source)
    return index


def collect_frames(adb, remote, local, index):
    """Collect outputs, reusing retained bytes only when device SHA-256 matches."""
    result = adb("shell", "-T", "sha256sum " + shlex.quote(remote + "/frames") + "/*", timeout=120)
    folder = local / "frames"; folder.mkdir(exist_ok=True)
    records = []
    for line in result.stdout.splitlines():
        digest, remote_file = line.split(None, 1)
        remote_file = remote_file.strip()
        name = remote_file.removeprefix(remote + "/frames/")
        if (not re.fullmatch(r"[0-9a-f]{64}", digest) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name)
                or name in {".", ".."} or remote_file != remote + "/frames/" + name):
            raise ValueError("Unexpected device output path or hash")
        destination = folder / name
        source = index.get(digest)
        if source is not None and source.is_file() and sha(source) == digest:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
            action = {"method": "retained_local_bytes", "source": str(source)}
        else:
            adb("pull", remote_file, str(destination))
            action = {"method": "adb_pull"}
        if sha(destination) != digest:
            raise ValueError("Collected frame hash mismatch: " + name)
        records.append({"path": "frames/" + name, "sha256": digest, **action})
    if not records:
        raise ValueError("No device frame outputs")
    return records


def verify_package(bundle):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import ScalarType

    manifest = json.loads((bundle / "manifest.json").read_text())
    model = bundle / "model.pte"
    if sha(model) != manifest["pte_sha256"]:
        raise ValueError("NSS PTE hash mismatch")
    program = deserialize_pte_binary(model.read_bytes()).program
    if len(program.execution_plan) != 1:
        raise ValueError("Expected one NSS method")
    plan = program.execution_plan[0]
    control = manifest.get("configuration")
    if control:
        if control not in {"cpu_fp32", "cpu_int8", "vulkan_fp32", "vulkan_fp16"}:
            raise ValueError("Unknown NSS control")
        backend = "VulkanBackend" if control.startswith("vulkan") else "XnnpackBackend"
        if (plan.name != "forward" or not plan.delegates or set(d.id for d in plan.delegates) != {backend}
                or [d.id for d in plan.delegates] != manifest["contract"]["delegates"]
                or [o.name for o in plan.operators] != manifest["contract"]["operators"]):
            raise ValueError("Control delegation contract mismatch")
        if backend == "VulkanBackend" and plan.operators:
            raise ValueError("Vulkan control must delegate all neural operators")
    else:
        if plan.name != "forward" or [d.id for d in plan.delegates] != ["VgfBackend"] or plan.operators:
            raise ValueError("Expected one VGF delegate and no CPU operators")
        payload = bytes(program.backend_delegate_data[plan.delegates[0].processed.index].data)
        if hashlib.sha256(payload).hexdigest() != manifest["source_vgf_sha256"]:
            raise ValueError("Embedded VGF differs from the model manifest")
    contract = manifest["contract"]
    if len(contract["inputs"]) != 1 or len(contract["outputs"]) != 2:
        raise ValueError("Expected one NSS input and two parameter outputs")
    nhwc = [[1, 544, 960, 12], [1, 136, 240, 36], [1, 544, 960, 4]]
    nchw = [[1, 12, 544, 960], [1, 36, 136, 240], [1, 4, 544, 960]]
    tensors = contract["inputs"] + contract["outputs"]
    shapes = [t["shape"] for t in tensors]
    if control:
        valid_layout = shapes == nchw
        order = [0, 1, 2, 3]
    else:
        valid_layout = shapes in [nhwc, nchw]
        order = [0, 1, 2, 3] if shapes == nhwc else [0, 2, 3, 1]
    if not valid_layout or any(t["dim_order"] != order or t["dtype"] != ("float32" if control else "int8") for t in tensors):
        raise ValueError("Unsupported NSS shape, type or physical layout")
    for kind in ["inputs", "outputs"]:
        if len(getattr(plan, kind)) != len(contract[kind]):
            raise ValueError("Manifest/PTE tensor count mismatch")
        for index, expected in zip(getattr(plan, kind), contract[kind]):
            tensor = plan.values[index].val
            if (tensor.scalar_type != (ScalarType.FLOAT if control else ScalarType.CHAR) or list(tensor.sizes) != expected["shape"]
                    or list(tensor.dim_order) != expected["dim_order"]):
                raise ValueError("Manifest/PTE type or physical layout mismatch")
    return manifest


def verify_sequence(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    files = {}
    for name, expected in manifest["files"].items():
        path = directory / name
        if (not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or Path(name).is_absolute() or ".." in Path(name).parts
                or not path.resolve().is_relative_to(directory.resolve())):
            raise ValueError("Sequence asset escapes its bundle")
        if sha(path) != expected:
            raise ValueError("Sequence hash mismatch: " + name)
        files[name] = path
    if "sequence.json" not in files:
        raise ValueError("Sequence manifest missing from verified file list")
    sequence = json.loads(files["sequence.json"].read_text())
    if sequence["schema_version"] != 1 or sequence["profile"] != "nss_v1_0_1_high_960x540":
        raise ValueError("Unsupported NSS sequence profile")
    if not 1 <= len(sequence["frames"]) <= 256:
        raise ValueError("Expected 1..256 frames")
    for index, frame in enumerate(sequence["frames"]):
        names = [frame["capture"]] if frame.get("source_format") == "safetensors_chw_raw" else [frame[k] for k in ["colour", "depth", "motion", "scatter_push", "pre_push", "post_push"]]
        has_seed = "history_seed" in frame
        seed = frame.get("history_seed")
        if has_seed:
            if not isinstance(seed, dict):
                raise ValueError("Invalid history seed")
            names += [seed[k] for k in ["colour", "temporal", "derivative"]]
        if (index == 0 and not (has_seed or frame.get("reset"))) or (has_seed and frame.get("reset")):
            raise ValueError("Invalid initial/reset history state")
        if any(name not in files for name in names):
            raise ValueError("Unverified frame asset")
    return manifest, sequence, files


def benchmark_sequence(sequence, warmups, repeats):
    if len(sequence["frames"]) != 1 or "history_seed" not in sequence["frames"][0]:
        raise ValueError("Fixed-input timing requires one captured frame with its recorded history")
    result = copy.deepcopy(sequence)
    result["scope"] = "Fixed captured frame replay with recorded history reloaded each iteration; not a temporal sequence or quality qualification"
    result["frames"] = [copy.deepcopy(sequence["frames"][0]) for _ in range(1 + warmups + repeats)]
    for index, frame in enumerate(result["frames"]):
        frame["save"] = index in {0, len(result["frames"]) - 1}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default=os.environ.get("ADB_SERIAL"))
    parser.add_argument("--bundle", type=Path, default=ROOT / "artifacts/nss-aot")
    parser.add_argument("--runtime", type=Path, help="Default: NSS runtime for --sequence, retained core runner otherwise")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--capture-cache", help="Verified capture.bin in an owned nss-capture UUID directory; caller owns cache cleanup")
    parser.add_argument("--allow-idle-spec-pid", type=int,
                        help="Explicit device-lock exception for one sleeping orphaned SPEC harness; workers still block")
    parser.add_argument("--benchmark", action="store_true", help="Time repeated fixed captured frames without tracing or per-call logging")
    parser.add_argument("--warmups", type=int, default=5, help="Extra discarded warm-ups after the first invocation")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--synthetic-smoke", action="store_true",
                        help="Use quantized zero input; proves execution only, never image quality")
    choice.add_argument("--input", type=Path, help="Already-preprocessed NHWC INT8 core input file")
    choice.add_argument("--sequence", type=Path, help="Captured input bundle; pre/postprocessing and history run on Android")
    parser.add_argument("--repeats", type=int, default=2, help="Measured repeats for --benchmark; executions for core-only checks")
    args = parser.parse_args()
    if not args.serial and not args.inspect_only:
        parser.error("Pass --serial or set ADB_SERIAL to your allocated device")
    if args.capture_cache and (not args.sequence or not re.fullmatch(r"/data/local/tmp/nx-image-lab/nss-capture-[0-9a-f-]{36}/capture.bin", args.capture_cache)):
        parser.error("--capture-cache requires --sequence and an owned capture-cache path")
    if not 1 <= args.repeats <= (100 if args.benchmark else 10) or not 0 <= args.warmups <= 100:
        parser.error("Invalid repeat/warm-up count")
    if args.benchmark and not args.sequence:
        parser.error("--benchmark requires --sequence")
    model = verify_package(args.bundle)
    configuration = model.get("configuration", "nx_int8")
    backend = "VulkanBackend" if configuration.startswith("vulkan") else ("XnnpackBackend" if configuration.startswith("cpu") else "VgfBackend")
    if backend != "VgfBackend" and not args.sequence:
        parser.error("NSS CPU/Vulkan controls require --sequence")
    sequence_info = verify_sequence(args.sequence) if args.sequence else None
    args.runtime = args.runtime or ROOT / "artifacts/nss-runtime"
    if not (args.preflight_only or args.inspect_only) and not (args.synthetic_smoke or args.input or args.sequence):
        parser.error("Choose --sequence, --synthetic-smoke or --input")
    runtime = json.loads((args.runtime / "runtime.json").read_text())
    if (args.sequence and backend == "VgfBackend" and model["contract"]["inputs"][0]["dim_order"] == [0, 2, 3, 1]
            and not runtime.get("supports_nss_int8_channels_last")):
        raise ValueError("Rebuild the NSS runtime to support the fresh AoT channels-last interface")
    if args.benchmark and not runtime.get("supports_nss_benchmark"):
        raise ValueError("Runtime does not support NSS benchmark mode")
    if backend == "VulkanBackend" and backend not in runtime.get("backends", []):
        raise ValueError("NSS runtime must be built with --with-vulkan for GPU controls")
    if runtime["executorch_version"] != "1.5.1":
        raise ValueError("Expected the retained ExecuTorch 1.5.1 runtime")
    runtime_files = ["executor_runner", "libc++_shared.so"]
    if args.sequence:
        if runtime.get("status") != "built_android_execution_pending" or "shader_sources" not in runtime:
            raise ValueError("--sequence requires the NSS-enabled executor_runner build")
        runtime_files += ["shaders/" + name + ".spv" for name in ["0_depth_scatter_init.comp",
                          "0_depth_scatter.comp", "fullscreen_triangle.vert", "1_pre_process.frag", "3_post_process.frag"]]
    for name in runtime_files:
        if sha(args.runtime / name) != runtime["files"][name]:
            raise ValueError(f"Runtime hash mismatch: {name}")
    if args.inspect_only:
        print(json.dumps({"model": model, "runtime": runtime, "sequence": sequence_info[1] if sequence_info else None}, indent=2))
        return 0

    run_id = str(uuid.uuid4())
    local = ROOT / "artifacts/nss-runs" / run_id
    local.mkdir(parents=True)
    if args.benchmark:
        source_manifest, sequence, files = sequence_info
        sequence = benchmark_sequence(sequence, args.warmups, args.repeats)
        sequence_path = local / "sequence.json"
        sequence_path.write_text(json.dumps(sequence, indent=2) + "\n")
        derived = copy.deepcopy(source_manifest)
        derived.update(source_manifest=source_manifest, scope=sequence["scope"])
        derived["files"]["sequence.json"] = sha(sequence_path)
        sequence_info = derived, sequence, {**files, "sequence.json": sequence_path}
    remote = "/data/local/tmp/nx-image-lab/nss-" + run_id
    report = {"status": "preflight", "created_unix": time.time(), "serial": args.serial,
              "configuration":configuration, "backend":backend,
              "launcher_sha256": sha(__file__),
              "remote": remote, "device_created": False, "model": model, "runtime": runtime,
              "runtime_program": "ExecuTorch executor_runner", "synthetic_smoke": args.synthetic_smoke,
              "quality_validated": False, "nx_counter_verified": False,
              "scope": "Android Vulkan preprocessing -> ExecuTorch PTE -> Vulkan reconstruction/history -> Android PNG" if args.sequence else "NSS neural-core integration only",
              "measurement_scope": "Tracing enabled; integration check, no benchmark/quality claim."}
    if args.benchmark:
        report.update(benchmark=True, protocol={"first_invocations_discarded": 1, "warmups": args.warmups,
                      "measured_repeats": args.repeats, "cpu_threads": 4, "event_tracer": False,
                      "per_call_logging": False, "fixed_input": True, "history_reseed_each_iteration": True},
                      measurement_scope="Fixed captured-frame synchronous replay. Processing excludes file loading, readback/PNG/debug saving and initialization; includes input/history upload, pre/post shaders and ET host transfers. No temporal quality or CPU speedup claim.")
    if sequence_info:
        report["sequence_manifest"] = sequence_info[0]
        report["sequence"] = sequence_info[1]

    def save():
        (local / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def adb(*parts, check=True, timeout=45):
        if parts and parts[0] in {"push", "pull"}:
            timeout = max(timeout, 300)
        if parts and parts[0] == "pull":
            parts = ("pull", "-z", "zstd", *parts[1:])
        return subprocess.run(["adb", "-s", args.serial, *parts], check=check,
                              capture_output=True, text=True, timeout=timeout)

    print("Report:", local / "report.json", flush=True)
    save()
    try:
        allowed_spec = read_spec_identity(args.serial, args.allow_idle_spec_pid) if args.allow_idle_spec_pid else None
        report["authorized_idle_spec"] = allowed_spec

        def gate(filename):
            check_device_idle(args.serial, local / filename, allowed_idle_spec=allowed_spec)

        gate("preflight.json")
        if args.preflight_only:
            report["status"] = "preflight_pass"
        else:
            uploads = [(args.runtime / name, name) for name in runtime_files]
            uploads.append((args.bundle / "model.pte", "model.pte"))
            if sequence_info:
                uploads += [(path, "sequence/" + name) for name, path in sequence_info[2].items()]
            else:
                required = int(np.prod(model["contract"]["inputs"][0]["shape"]))
                input_file = local / "input.i8"
                if args.synthetic_smoke:
                    zero = model["quantization"]["inputs"]["_PreprocessTensor"]["SINT"]["zero_point"]
                    input_file.write_bytes(np.full(required, zero, dtype=np.int8).tobytes())
                else:
                    if args.input.stat().st_size != required:
                        raise ValueError(f"Expected {required} raw INT8 input bytes")
                    input_file.write_bytes(args.input.read_bytes())
                report["input_sha256"] = sha(input_file)
                uploads.append((input_file, "input.i8"))
            report["device_fingerprint"] = adb("shell", "getprop", "ro.build.fingerprint").stdout.strip()
            gate("before-staging.json")
            adb("shell", "test", "!", "-e", remote)
            adb("shell", "mkdir", "-p", remote)
            report.update(status="staging", device_created=True)
            save()
            for directory in sorted({str(Path(name).parent) for _, name in uploads} - {"."}):
                adb("shell", "mkdir", "-p", remote + "/" + directory)
            for source, name in uploads:
                if args.capture_cache and name == "sequence/capture.bin":
                    if adb("shell", "sha256sum", args.capture_cache).stdout.split()[0] != sha(source):
                        raise ValueError("Shared device capture hash mismatch")
                    # Hard links were rejected on the test phone. A local
                    # copy stays inside the run's canonical asset root.
                    adb("shell", "cp", args.capture_cache, remote + "/" + name, timeout=120)
                    report["reused_device_capture"] = {"remote": args.capture_cache, "sha256": sha(source)}
                else:
                    adb("push", "-z", "zstd", str(source), remote + "/" + name)
                if adb("shell", "sha256sum", remote + "/" + name).stdout.split()[0] != sha(source):
                    raise ValueError("Transferred file hash mismatch: " + name)
            adb("shell", "chmod", "755", remote + "/executor_runner")
            gate("before-execution.json")
            if args.benchmark:
                (local / "thermal-before.txt").write_text(adb("shell", "dumpsys", "thermalservice", check=False).stdout)
            expected_executions = len(sequence_info[1]["frames"]) if sequence_info else args.repeats
            deadline = 300 if args.sequence else 90
            command = ["timeout", str(deadline), "env", "LD_LIBRARY_PATH=" + remote,
                       "EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES=", "EXECUTORCH_VGF_ENABLE_NEURAL_STATISTICS=",
                       "NX_VGF_CACHED_OUTPUT=1", remote + "/executor_runner",
                       "--model_path=" + remote + "/model.pte", "--etdump_path=" + remote + "/model.etdump",
                       "--cpu_threads=4", "--print_output=none"]
            if args.sequence:
                command += ["--nss_sequence=" + remote + "/sequence/sequence.json",
                            "--nss_shaders=" + remote + "/shaders", "--nss_output=" + remote + "/frames"]
                if backend != "VgfBackend":
                    command += ["--nss_backend=" + backend]
                if args.benchmark:
                    command += ["--nss_benchmark=true"]
            else:
                command += ["--inputs=" + remote + "/input.i8", "--output_file=" + remote + "/output",
                            "--num_executions=" + str(args.repeats)]
            report.update(status="running", command=shlex.join(command), execution_started=True)
            save()
            result = adb("shell", "-T", report["command"], check=False, timeout=deadline + 20)
            log = result.stdout + result.stderr
            (local / "runner.log").write_text(log)
            report.update(returncode=result.returncode, vgf_execution_count=log.count("VGF execute:"))
            gate("after-execution.json")
            if args.benchmark:
                (local / "thermal-after.txt").write_text(adb("shell", "dumpsys", "thermalservice", check=False).stdout)
            if args.sequence:
                if result.returncode == 0:
                    report["status"] = "collecting"; save()
                    report["frame_collection"] = collect_frames(adb, remote, local, retained_output_index())
                else:
                    # Preserve partial diagnostics when execution failed.
                    adb("pull", remote + "/frames", str(local / "frames"), check=False)
            expected_vgf = expected_executions if backend == "VgfBackend" else 0
            if result.returncode or (not args.benchmark and report["vgf_execution_count"] != expected_vgf):
                raise RuntimeError("ExecuTorch execution or VGF delegation check failed; see runner.log")
            outputs = []
            for index, tensor in enumerate(model["contract"]["outputs"] if not args.sequence else []):
                path = local / f"output-{index}.bin"
                adb("pull", remote + "/" + path.name, str(path))
                if path.stat().st_size != int(np.prod(tensor["shape"])):
                    raise ValueError("Output byte count differs from PTE metadata")
                values = np.frombuffer(path.read_bytes(), dtype=np.int8)
                outputs.append({"path": path.name, "sha256": sha(path), "shape": tensor["shape"],
                                "min_code": int(values.min()), "max_code": int(values.max())})
            if args.sequence:
                pipeline = json.loads((local / "frames/pipeline.json").read_text())
                if pipeline["status"] != "executed_quality_unvalidated" or len(pipeline["frames"]) != expected_executions:
                    raise ValueError("Android processing pipeline incomplete")
                for index, frame in enumerate(sequence_info[1]["frames"]):
                    if frame.get("save_linear"):
                        if (local / "frames" / f"frame-{index:03d}-linear-r11g11b10.bin").stat().st_size != 8294400:
                            raise ValueError("Raw accuracy output byte count mismatch")
                    if not frame.get("save", True):
                        continue
                    prefix = local / "frames" / f"frame-{index:03d}"
                    for suffix, size in [("-input.i8", 6266880), ("-kpn.i8", 1175040),
                                         ("-temporal.i8", 2088960), ("-linear-r11g11b10.bin", 8294400)]:
                        if Path(str(prefix) + suffix).stat().st_size != size:
                            raise ValueError("Android output byte count mismatch")
                    from PIL import Image
                    for suffix, size in [("-input.png", (960, 540)), ("-nss.png", (1920, 1080))]:
                        with Image.open(str(prefix) + suffix) as image:
                            if image.size != size:
                                raise ValueError("Android PNG extent mismatch")
                            image.verify()
                report["pipeline"] = pipeline
                if args.benchmark:
                    if (pipeline.get("vgf_delegate_calls") != expected_vgf or not pipeline.get("benchmark")
                            or pipeline.get("event_tracer") or pipeline.get("per_call_logging")):
                        raise ValueError("Benchmark tracing/delegation contract violated")
                    report["vgf_execution_count"] = pipeline["vgf_delegate_calls"]
                    measured = pipeline["frames"][1 + args.warmups:]
                    report["aggregate_ms"] = {key: {"p50": float(np.median([r[key] for r in measured])),
                        "p95": float(np.percentile([r[key] for r in measured], 95)),
                        "mean": float(np.mean([r[key] for r in measured])), "count": len(measured)}
                        for key in ["executorch_method_ms", "executorch_call_ms", "preprocess_ms", "postprocess_ms",
                                    "processing_ms", "upload_and_history_ms", "input_readback_ms", "output_upload_ms", "load_ms"]}
                    # Captured history is restored every time. Determinism is an
                    # integration check, not a comparison against ground truth.
                    for suffix in ["input.i8", "kpn.i8", "temporal.i8", "linear-r11g11b10.bin", "nss.png"]:
                        first = local / "frames" / ("frame-000-" + suffix)
                        last = local / "frames" / (f"frame-{expected_executions-1:03d}-" + suffix)
                        if sha(first) != sha(last):
                            raise ValueError("Fixed-input output changed across repetitions: " + suffix)
                    report["first_last_output_bit_exact"] = True
                outputs = [{"path": str(p.relative_to(local)), "sha256": sha(p)}
                           for p in sorted((local / "frames").iterdir()) if p.is_file()]
            if not args.benchmark:
                adb("pull", remote + "/model.etdump", str(local / "model.etdump"))
            collected = [item["path"] for item in outputs]
            if not args.benchmark:
                collected.append("model.etdump")
            report["downloaded_artifacts"] = verify_downloads(adb, remote, local, collected)
            report["artifact_download"] = "device_and_host_sha256_verified"
            report.update(status="executed_quality_unvalidated", outputs=outputs)
    except DeviceBusy as error:
        report.update(status="skipped_busy" if not report["device_created"] else "invalidated_busy",
                      error=str(error))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        if isinstance(error, subprocess.CalledProcessError):
            report["command_stderr"] = error.stderr
    finally:
        if report["device_created"] and report.get("execution_started") and not report.get("artifact_download"):
            report["device_cleanup"] = "retained_for_artifact_recovery"
        elif report["device_created"]:
            try:
                adb("shell", "rm", "-rf", remote)
                adb("shell", "test", "!", "-e", remote)
                adb("shell", "test", "!", "-L", remote)
                adb("shell", "rmdir", "/data/local/tmp/nx-image-lab", check=False)
                report["device_cleanup"] = "verified"
            except Exception as error:
                report["device_cleanup"] = "failed: " + str(error)
        save()
    print(json.dumps({key: report.get(key) for key in
                      ["status", "device_created", "vgf_execution_count", "device_cleanup", "error"]}, indent=2))
    return 0 if report["status"] in {"preflight_pass", "executed_quality_unvalidated"} and report.get("device_cleanup", "verified") == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
