"""Assemble and check the local Android NSS three-frame replay without ADB."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tarfile

root = Path(__file__).resolve().parents[2]
art = root / "artifacts"
out = art / "android"
build = root / ".cache/nss-dec"
android = build / "android-build"
llvm = Path.home() / "Library/Android/sdk/ndk/30.0.15729638/toolchains/llvm/prebuilt/darwin-x86_64"
runtime = out / "runtime"
runtime.mkdir(exist_ok=True)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name in ("nss_async_frame_benchmark", "vgf_async_qualification", "vgf_async_smoke"):
    shutil.copy2(android / name, runtime / name)
shutil.copy2(android / "executorch/backends/vulkan_shared/libexecutorch_vulkan_shared_runtime.so", runtime)
shutil.copy2(llvm / "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so", runtime)
for binary in runtime.iterdir():
    elf = subprocess.check_output([llvm / "bin/llvm-readelf", "-h", "-d", binary], text=True)
    assert "AArch64" in elf
    for line in elf.splitlines():
        if "(NEEDED)" in line:
            dep = line.split("[")[1].split("]")[0]
            assert (runtime / dep).exists() or dep in {"libc.so","libm.so","libdl.so","liblog.so","libandroid.so","libvulkan.so"}, dep
    if binary.name != "libc++_shared.so":
        subprocess.run([llvm / "bin/llvm-strip", "--strip-debug", binary], check=True)
assets = out / "assets"
assets.mkdir(exist_ok=True)
shutil.copy2(art / "export/model.pte", assets)
shutil.copy2(art / "nss-sequence-accuracy/capture.bin", assets)
shutil.copy2(art / "nss-sequence-accuracy/sequence.json", assets / "smoke-sequence.json")
shutil.copytree(art / "shaders", assets / "shaders", dirs_exist_ok=True)
shutil.copy2(root / "expected.sha256", assets)
inspection = subprocess.check_output([build / "host-build/vgf_async_smoke","inspect", assets / "model.pte"],text=True)
assert "direct_static_vgf=true" in inspection
(out / "inspection.txt").write_text(inspection)
files = [p for folder in (runtime,assets) for p in sorted(folder.rglob("*")) if p.is_file()]
(out / "SHA256SUMS").write_text("".join(digest(p)+"  "+str(p.relative_to(out))+"\n" for p in files))
archive = out / "nss-android-arm64.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for p in files + [out / "SHA256SUMS"]:
        tar.add(p, arcname=p.relative_to(out))
with tarfile.open(archive) as tar:
    for p in files:
        assert tar.extractfile(str(p.relative_to(out))).read() == p.read_bytes()
print(inspection, archive, archive.stat().st_size)
