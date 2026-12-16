from pathlib import Path
import hashlib
import json
import urllib.request

folder = Path("native/third_party/stb")
manifest = json.loads((folder / "provenance.json").read_text())
for name in ("stb_image.h", "stb_image_write.h", "LICENSE"):
    item = manifest["files"][name]
    with urllib.request.urlopen(item["url"], timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise SystemExit(f"Checksum mismatch for {name}")
    (folder / name).write_bytes(data)
    print(name, "OK")
