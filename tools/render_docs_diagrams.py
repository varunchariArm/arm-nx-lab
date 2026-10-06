#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate static, self-contained documentation SVGs using only Python's stdlib."""

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
INK = "#172b40"
MUTED = "#42576c"
BLUE = "#eaf3fc"
GREEN = "#e8f6ef"


class Diagram:
    def __init__(self, title, description, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker></defs>',
            f'<rect width="960" height="{height}" rx="12" fill="#ffffff"/>',
        ]
        self.text(28, 38, title, size=24, bold=True, anchor="start")

    def text(self, x, y, lines, size=18, bold=False, anchor="middle", color=INK):
        if isinstance(lines, str):
            lines = [lines]
        self.parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
            f'font-weight="{600 if bold else 400}">'
            + "".join(f'<tspan x="{x}" dy="{0 if i == 0 else size + 6}">{escape(line)}</tspan>'
                      for i, line in enumerate(lines))
            + '</text>'
        )

    def box(self, x, y, w, h, lines, fill=BLUE, size=18):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'rx="9" fill="{fill}" stroke="#afc2d3"/>')
        if isinstance(lines, str):
            lines = [lines]
        self.text(x + w / 2, y + h / 2 - (len(lines) - 1) * (size + 6) / 2 + size * .34,
                  lines, size=size)

    def arrow(self, points, dashed=False):
        coords = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="6 5"' if dashed else ''
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{MUTED}" '
                          f'stroke-width="2" marker-end="url(#arrow)"{dash}/>')

    def section(self, y, label):
        self.text(28, y, label, size=16, bold=True, anchor="start", color=MUTED)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text("\n".join(self.parts + ['</svg>', '']))


def overview():
    d = Diagram("NSS: checkpoint to Android output",
                "Host AoT compiles the QAT checkpoint into VGF in a PTE. Android preprocesses "
                "renderer captures, runs ExecuTorch on NX and reconstructs frames with history. "
                "The host scores the downloaded outputs against withheld ground truth.", 660)
    d.section(79, "1   HOST / AHEAD-OF-TIME COMPILATION")
    d.box(28, 100, 260, 82, ["Published NSS", "INT8 QAT checkpoint"])
    d.box(348, 100, 264, 82, ["torch.export / VgfPartitioner", "TOSA INT / model-converter"], size=17)
    d.box(672, 100, 260, 82, ["Fresh VGF", "inside model.pte"])
    d.arrow([(288, 141), (348, 141)])
    d.arrow([(612, 141), (672, 141)])
    d.arrow([(802, 182), (802, 216), (630, 216), (630, 310), (480, 310), (480, 330)])
    d.text(714, 207, "Deploy PTE", size=15)
    d.section(254, "2   ANDROID / ONE EXECUTOR_RUNNER PROCESS")
    d.text(158, 294, "Color, depth, motion, jitter", size=16)
    d.arrow([(158, 302), (158, 330)])
    d.box(28, 330, 260, 82, ["Vulkan preprocessing", "INT8 input + history"], GREEN)
    d.box(348, 330, 264, 82, ["ExecuTorch method", "VgfBackend → NX INT8"], GREEN)
    d.box(672, 330, 260, 82, ["Vulkan reconstruction", "HDR frame + history"], GREEN)
    d.arrow([(288, 371), (348, 371)])
    d.arrow([(612, 371), (672, 371)])
    d.arrow([(802, 412), (802, 453), (158, 453), (158, 412)], dashed=True)
    d.text(480, 444, "Persistent history → next frame", size=16)
    d.arrow([(902, 412), (902, 559), (612, 559)])
    d.text(794, 550, "Verified download", size=15)
    d.section(512, "3   HOST / EVALUATION")
    d.box(348, 524, 264, 70, ["HDR / PNG / timings", "Quality scoring + gallery"])
    d.box(28, 524, 260, 70, ["Withheld ground truth", "Scoring only"])
    d.arrow([(288, 559), (348, 559)])
    d.text(28, 632, "NSS predicts reconstruction parameters; the Android shaders produce the final image.",
           size=16, anchor="start", color=MUTED)
    d.save("nss-overview.svg")


def architecture():
    d = Diagram("NSS software architecture",
                "Three host build paths supply a workload-gated ADB deployment. In one Android "
                "process, Vulkan preprocessing feeds an INT8 adapter, ExecuTorch and NX. Vulkan "
                "reconstruction updates persistent history and emits outputs for host scoring.", 994)
    d.section(79, "HOST / BUILD, PACKAGE AND DEPLOY")
    for x, top, bottom in [
        (28, ["Verified QAT checkpoint", "torch.export + VgfPartitioner"], ["TOSA INT + converter", "Fresh VGF in model.pte"]),
        (348, ["ET + VGF sources", "Android NDK"], ["Android executor_runner", "Compiled Vulkan shaders"]),
        (668, ["Official renderer capture", "Color / depth / motion"], ["Raw sequence bundle", "Jitter / exposure / history"]),
    ]:
        d.box(x, 100, 264, 74, top, size=17)
        d.box(x, 211, 264, 74, bottom, size=17)
        d.arrow([(x + 132, 174), (x + 132, 211)])
        d.arrow([(x + 132, 285), (x + 132, 311), (480, 311), (480, 338)])
    d.box(280, 338, 400, 56, "ADB launcher + workload gate")
    d.arrow([(480, 394), (480, 459)])
    d.section(434, "ANDROID / ONE APPLICATION PROCESS")
    d.box(280, 459, 400, 54, "Load raw frame + metadata", GREEN)
    d.arrow([(480, 513), (480, 540)])
    d.box(280, 540, 400, 62, ["App Vulkan context", "Depth scatter + preprocessing"], GREEN, size=17)
    d.arrow([(480, 602), (480, 630)])
    d.box(280, 630, 400, 54, "INT8 interface adapter", GREEN)
    d.arrow([(480, 684), (480, 711)])
    d.box(280, 711, 400, 64, ["ExecuTorch Method::execute", "VgfBackend / NX data graph"], GREEN)
    d.text(28, 644, ["App and ET/VGF", "contexts exchange", "host-visible bytes."],
           size=16, anchor="start", color=MUTED)
    d.arrow([(480, 775), (480, 802)])
    d.box(280, 802, 400, 54, "Vulkan reconstruction", GREEN)
    d.box(730, 638, 202, 90, ["Persistent color,", "derivative and", "temporal history"], GREEN, size=16)
    d.arrow([(680, 829), (831, 829), (831, 728)])
    d.arrow([(831, 638), (831, 571), (680, 571)], dashed=True)
    d.text(815, 551, "Next frame", size=15)
    d.arrow([(480, 856), (480, 897)])
    d.box(150, 897, 660, 70, ["HDR / selected PNGs / timings → verified ADB download",
                             "Host ground-truth scoring + comparison gallery"], size=17)
    d.save("nss-architecture.svg")


def lifecycle():
    d = Diagram("Runtime frame lifecycle",
                "The launcher stages PTE, capture, shaders and metadata. The Android runner validates "
                "the model, then exchanges input and output tensors with application Vulkan shaders, "
                "ExecuTorch and VGF/NX for each frame. The launcher verifies results before cleanup.", 932)
    d.box(28, 65, 904, 56, "ADB launcher stages PTE, capture, shaders and sequence.json", size=18)
    d.text(28, 154, "Runner validates the model method and tensor contract before processing frames.",
           size=17, anchor="start")
    xs = [126, 366, 630, 834]
    for x, labels in zip(xs, [["Android", "executor_runner"], ["App Vulkan", "context"],
                              ["ExecuTorch", "method"], ["VGF / NX", "context"]]):
        d.box(x - 94, 180, 188, 66, labels, size=17)
        d.parts.append(f'<path d="M {x} 246 V 823" stroke="#bccbd8" stroke-dasharray="5 5"/>')
    d.parts.append('<rect x="28" y="265" width="904" height="558" rx="9" '
                   'fill="none" stroke="#91bda7" stroke-width="2"/>')
    d.text(43, 289, "EACH CAPTURED FRAME", size=14, bold=True, anchor="start", color=MUTED)

    def message(a, b, y, label, dashed=False):
        d.arrow([(xs[a], y), (xs[b], y)], dashed=dashed)
        lines = [label] if isinstance(label, str) else label
        d.text((xs[a] + xs[b]) / 2, y - 10 - (len(lines) - 1) * 21, lines, size=15)

    message(0, 1, 332, "Upload inputs + history")
    d.box(258, 353, 216, 60, ["Depth scatter + preprocess", "12-channel INT8"], GREEN, size=15)
    message(1, 0, 451, "Host-visible INT8 bytes", True)
    message(0, 2, 505, "Prepare tensor; Method::execute()")
    message(2, 3, 558, "Execute VGF delegate")
    message(3, 2, 622, ["INT8 KPN +", "temporal outputs"], True)
    message(2, 0, 677, "Output tensors", True)
    message(0, 1, 731, ["Upload parameters", "+ temporal output"])
    d.box(240, 752, 252, 60, ["Reconstruct 1080p HDR", "Advance ping-pong history"], GREEN, size=15)
    d.box(28, 851, 904, 56, ["Return HDR, selected PNGs, timings and hashes to the ADB launcher.",
                            "Verify downloads, then remove only owned device staging."], size=17)
    d.save("nss-frame-lifecycle.svg")


if __name__ == "__main__":
    overview()
    architecture()
    lifecycle()
    print(f"Rendered 3 SVG diagrams in {OUT}")
