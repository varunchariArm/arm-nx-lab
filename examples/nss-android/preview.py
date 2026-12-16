from pathlib import Path
import json
import math
import sys
import numpy as np
from PIL import Image

assets, results = map(Path, sys.argv[1:])
frames = json.loads((assets / "smoke-sequence.json").read_text())["frames"]
out = results / "previews"
out.mkdir(exist_ok=True)

def display(bits, exposure):
    # The channels share the FP16 exponent bias. Restore the missing low bits.
    rgb = np.stack([((bits >> pos) & mask) << shift
                    for pos, mask, shift in [(0, 2047, 4), (11, 2047, 4), (22, 1023, 5)]], -1)
    linear = rgb.astype("<u2").view("<f2").astype(float)
    if not np.isfinite(linear).all():
        raise ValueError("Non-finite HDR value")
    x = linear * float(exposure)
    y = x / (1 + x)
    srgb = np.where(y <= 0.0031308, 12.92*y, 1.055*y**(1/2.4)-0.055)
    return Image.fromarray(np.rint(srgb.clip(0, 1)*255).astype("uint8"))

def original(frame):
    # Match the runner's round-to-nearest-even conversion from planar FP16.
    data = np.fromfile(assets / "capture.bin", "<u2", 3*540*960, offset=frame["offset"])
    packed = np.zeros((540, 960), dtype=np.uint32)
    for plane, shift, pos in zip(data.reshape(3, 540, 960), (4, 4, 5), (0, 11, 22)):
        v = plane.astype(np.uint32) & 32767
        rounded = (v + (1 << (shift-1)) - 1 + ((v >> shift) & 1)) >> shift
        packed |= np.minimum(rounded, (31 << (10-shift))-1) << pos
    return packed

for i, frame in enumerate(frames):
    name = f"frame-{i:03d}"
    exposure = np.float32(math.exp(frame["exposure_override_log"]))
    hdr = np.fromfile(results / f"{name}-linear-r11g11b10.bin", "<u4").reshape(1080, 1920)
    low = display(original(frame), exposure)
    high = display(hdr, exposure)
    low.save(out / f"{name}-input.png")
    high.save(out / f"{name}-nss.png")
    pair = Image.new("RGB", (3840, 1080))
    pair.paste(low.resize(high.size, Image.Resampling.NEAREST))
    pair.paste(high, (1920, 0))
    pair.save(out / f"{name}-pair.png")
    # Keep the same window in both halves. Show each output pixel twice.
    detail = Image.new("RGB", (544, 176))
    for col in (0, 1):
        x = 1232 + col * 1920
        detail.paste(pair.crop((x, 498, x+272, 674)), (272*col, 0))
    detail.resize((1088, 352), Image.Resampling.NEAREST).save(out / f"{name}-detail.png")
    print(name, "reset" if frame["reset"] else "history", out)
