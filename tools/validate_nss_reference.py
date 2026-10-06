#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the published FP32 NSS temporal pipeline on a real captured crop.

Host reference only: this does not exercise the quantized VGF or Android.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".cache/nss-python"),
               str(ROOT / ".cache/src/neural-graphics-model-gym/src")]

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from ng_model_gym.core.config.config_model import ConfigModel
from ng_model_gym.usecases.nss.data.process_functions import process_nss_data
from ng_model_gym.usecases.nss.model.model_v1 import NSSV1Model


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def params():
    config = json.loads((ROOT / ".cache/src/neural-graphics-model-gym/src/ng_model_gym/usecases/nss/configs/nss_v1_template.json").read_text())
    config["model"].update(processing_backend="torch", gt_history_augmentation=False)
    config["dataset"]["path"] = {key: str(ROOT / "artifacts/nss-reference/dataset")
                                  for key in ["train", "validation", "test"]}
    return ConfigModel.model_validate(config)


def save_png(path, tensor):
    rgb = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    assert np.isfinite(rgb).all()
    Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path)


def psnr(a, b):
    mse = float((a.double() - b.double()).square().mean())
    return -10 * np.log10(mse) if mse else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--full-resolution", action="store_true", help="Use the verified official 100-frame test sequence")
    parser.add_argument("--qat", action="store_true", help="Published QAT numerical reference; Q/DQ simulation, not a CPU timing result")
    args = parser.parse_args()
    assert 2 <= args.frames <= (100 if args.full_resolution else 99)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    root = ROOT / "artifacts/nss-reference"
    out = root / (("host-qat" if args.qat else "host-fp32") + ("-full-resolution" if args.full_resolution else ""))
    out.mkdir(exist_ok=True)
    weights = root / ("assets/nss_v1_0_1_high_int8.pt" if args.qat else "assets/nss_v1_0_1_high_fp32.pt")
    asset_manifest = json.loads((root / "assets.json").read_text())
    expected = next(x["sha256"] for x in asset_manifest["files"] if x["path"] == weights.name)
    assert sha(weights) == expected
    data_manifest = json.loads((root / ("dataset-full-resolution.json" if args.full_resolution else "dataset.json")).read_text())
    dataset = ROOT / data_manifest["path"]
    assert sha(dataset) == data_manifest["sha256"]
    config = params()
    model = NSSV1Model(config).eval()
    if args.qat:
        from nss_core import core
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e
        model.autoencoder = convert_pt2e(core("qat"))
    else:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    metric_key="nss_qat_psnr_rgb_db" if args.qat else "nss_fp32_psnr_rgb_db"
    rows = []
    keys = ["colour_linear", "ground_truth_linear", "motion", "depth", "depth_params",
            "exposure", "jitter", "render_size", "zNear", "zFar", "motion_lr"]
    first = None
    with torch.inference_mode(), safe_open(dataset, framework="pt", device="cpu") as data:
        for index in range(args.frames):
            frame = {key: data.get_slice(key)[index:index + 1].clone() for key in keys}
            frame["seq"] = torch.ones(1, 1)
            inputs, truth = process_nss_data(frame, augment=False, exposure=config.dataset.exposure,
                                            tonemapper=config.dataset.tonemapper)
            if first is None:
                first = {key: value.clone() for key, value in inputs.items()}
            prepared = model.set_buffers(inputs)
            result = model.core_forward(prepared)
            model.update_buffers(prepared, result)
            predicted = result["output"]
            assert predicted.shape == truth.shape and torch.isfinite(predicted).all()
            if args.full_resolution:
                h,w=truth.shape[-2:];lh,lw=inputs["colour_linear"].shape[-2:]
                yy,xx=torch.meshgrid(torch.arange(h,dtype=torch.float32),torch.arange(w,dtype=torch.float32),indexing="ij")
                jitter=inputs["jitter"].reshape(2)
                grid=torch.stack(((xx+.5)/w*2-1-jitter[1]*2/lw,(yy+.5)/h*2-1-jitter[0]*2/lh),dim=-1).unsqueeze(0)
                linear=torch.nn.functional.grid_sample(inputs["colour_linear"],grid,mode="bicubic",padding_mode="border",align_corners=False).clamp_min(0)
                exposed=linear*inputs["exposure"];bicubic=exposed/(1+exposed)
            else:
                bicubic = torch.nn.functional.interpolate(inputs["colour"], size=truth.shape[-2:],
                                                           mode="bicubic", align_corners=False).clamp(0, 1)
            # Compare tonemapped RGB, shave four HR pixels to limit crop-boundary effects.
            region = (slice(None), slice(None), slice(4, -4), slice(4, -4))
            row = {"frame": index, metric_key: psnr(predicted[region], truth[region]),
                   "bicubic_psnr_rgb_db": psnr(bicubic[region], truth[region])}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if index in {0, args.frames // 2, args.frames - 1}:
                for name, tensor in [("input", inputs["colour"]), ("reference", truth),
                                     ("nss-qat" if args.qat else "nss-fp32", predicted), ("bicubic", bicubic)]:
                    save_png(out / f"frame-{index:03d}-{name}.png", tensor)
            if index == 0:
                first_output = predicted.clone()
        model.reset_history_buffers()
        replay = model.core_forward(model.set_buffers(first))["output"]
        torch.testing.assert_close(replay, first_output, rtol=0, atol=0)
    report = {"status": "host_qat_reference_executed" if args.qat else "host_fp32_reference_pass", "frames": rows,
              "reference_arithmetic": "FP32 convolution with frozen published Q/DQ parameters" if args.qat else "Original FP32 model",
              "mean_psnr_rgb_db": float(np.mean([r[metric_key] for r in rows])),
              "mean_bicubic_psnr_rgb_db": float(np.mean([r["bicubic_psnr_rgb_db"] for r in rows])),
              "input_shape": list(inputs["colour"].shape), "output_shape": list(truth.shape),
              "history_reset_replay_bit_exact": True,
              "weights_sha256": expected, "dataset": data_manifest,
              "quality_scope": "One official full-resolution sequence, with jitter-corrected scene-linear bicubic baseline; Reinhard float RGB, exposure log=2, 4-pixel HR border. Independent Model Gym host reference, not Android performance." if args.full_resolution else "One captured crop sequence; Reinhard-tonemapped float RGB with configured exposure 2 and 4-pixel HR border shaved. Bicubic is spatial only. No dataset-wide, INT8/NX, timing or energy qualification.",
              "recipe_sha256": sha(__file__)}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
