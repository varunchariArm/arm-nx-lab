# Working in Arm NX Lab

## Purpose

Maintain a reproducible NSS source-to-Android demonstration using ExecuTorch's
VGF delegate on NX. Keep model preparation and evaluation on the host, and
application preprocessing, inference, reconstruction and history on Android.

## Source and scope

- Read `README.md`, `docs/NSS_GREENFIELD_SETUP.md` and the relevant technical
  contract before changing a stage.
- Keep this example focused on NSS. Do not import abandoned model experiments,
  internal Confluence/Jira material, device inventories or local benchmark dumps.
- Do not commit `.cache/`, `.venv/`, `artifacts/`, weights, captures, binaries,
  credentials or SSH keys. Preserve upstream license notices and dependency pins.
- Pin source revisions and verify asset hashes. A dependency upgrade is a new
  qualification task, not a silent substitution.
- Make paths relative to the checkout. Require an explicit device serial via
  `--serial` or `ADB_SERIAL`; never add a developer's device address as a default.

## Architecture contracts

- Retain the ExecuTorch PTE loader, method execution and backend registration.
  Do not substitute scenario-runner for the application's inference path.
- Fresh NX exports must identify `fresh_checkpoint_aot`, one `VgfBackend`, zero
  portable operators and the documented INT8 tensor/layout contract.
- Preserve frozen checkpoint quantization and audited INT32 biases. Do not
  silently recalibrate or retrain the model.
- Keep ground truth out of inference. Preserve scene reset and temporal history
  semantics. Distinguish a recurrent quality sequence from fixed-input timing.
- Record source, model, patch, shader and executable hashes in generated manifests.
- Keep `native/runtime/patches/vgf-cached-output.patch` exact: the builder compares
  the complete ExecuTorch diff with this file. Do not modify downloaded source
  without an explicit, reviewed patch and updated provenance.

## Device use

- Use only the user's allocated device and respect the workload guard. Do not
  stop competing processes, change clocks, install apps or replace drivers as
  part of the normal runbook.
- Stage only in UUID-owned directories. Verify downloads against device hashes
  before cleanup; never recursively delete a shared device parent directory.
- Keep failed-run evidence and report the failure accurately. A successful
  inference is not an accuracy pass.

## Verification

Run the source tests with:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Generated-package integration cases skip when inputs are absent. After asset
preparation, export and runtime build, run the suite again and
`tools/validate_nss_pipeline.py`. Use `run_nss_pte.py --inspect-only` before device
execution. Changes to model math, shaders or ABI need the five-backend device
comparison and quality gates in the runbook. Do not claim skipped checks passed.

Keep documentation links valid. Report exactly which build, host and device
checks ran, and separate graph-only latency, application processing latency,
quality and hardware-activity evidence.
