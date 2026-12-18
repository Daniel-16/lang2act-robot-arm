#!/usr/bin/env python3
"""Publication figures, as vector SVG and PDF.

No matplotlib. The charts here are simple, ``rsvg-convert`` is already present
on the target machine, and hand-built SVG gives tighter control over a paper's
typography than matplotlib's defaults -- at the cost of writing the axes, which
for four figures is cheaper than a 40 MB dependency.

Every figure that can be is **measured here rather than transcribed**, so a
number in the paper cannot drift from the code that produced it. Figures 4 and
5 re-run perception; figure 6 reads logged runs.

    python scripts/figures.py            # everything that needs no LLM
    python scripts/figures.py --only 5   # just the lighting cliff
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

# A muted, print-safe palette. Distinguishable in greyscale by lightness, which
# matters because a reviewer may well print the paper.
INK = "#1a1a1a"
GRID = "#d8d8d8"
MUTED = "#6b7280"
SERIES = ("#2f5fd0", "#c2410c", "#15803d", "#7c3aed")
FONT = "Helvetica, Arial, sans-serif"


# --------------------------------------------------------------------------- #
# A very small SVG chart kit
# --------------------------------------------------------------------------- #


class Canvas:
    """An SVG document with a single linear-mapped plot area."""

    def __init__(self, width: int, height: int, *, pad=(56, 18, 44, 58)):
        self.w, self.h = width, height
        self.top, self.right, self.bottom, self.left = pad
        self.parts: list[str] = []
        self.x0, self.x1 = 0.0, 1.0
        self.y0, self.y1 = 0.0, 1.0

    # -- coordinate mapping ------------------------------------------------
    @property
    def plot_w(self) -> float:
        return self.w - self.left - self.right

    @property
    def plot_h(self) -> float:
        return self.h - self.top - self.bottom

    def limits(self, x0, x1, y0, y1) -> None:
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def px(self, x: float) -> float:
        span = (self.x1 - self.x0) or 1.0
        return self.left + (x - self.x0) / span * self.plot_w

    def py(self, y: float) -> float:
        span = (self.y1 - self.y0) or 1.0
        return self.top + self.plot_h - (y - self.y0) / span * self.plot_h

    # -- primitives --------------------------------------------------------
    def text(self, x, y, s, *, size=11, anchor="start", fill=INK, weight="normal",
             rotate=None):
        trans = f' transform="rotate({rotate},{x},{y})"' if rotate else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}"{trans}>'
            f"{_escape(s)}</text>"
        )

    def line(self, x1, y1, x2, y2, *, stroke=INK, width=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>'
        )

    def rect(self, x, y, w, h, *, fill, opacity=1.0, stroke="none"):
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" '
            f'height="{max(h, 0):.1f}" fill="{fill}" fill-opacity="{opacity}" '
            f'stroke="{stroke}"/>'
        )

    def path(self, points, *, stroke, width=2.0, dash=None):
        if not points:
            return
        d = "M " + " L ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in points)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="round"{dash_attr}/>'
        )

    def dot(self, x, y, *, fill, r=3.2):
        self.parts.append(
            f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="{r}" '
            f'fill="{fill}"/>'
        )

    # -- axes --------------------------------------------------------------
    def yaxis(self, ticks, *, label="", fmt="{:g}", grid=True):
        for t in ticks:
            y = self.py(t)
            if grid:
                self.line(self.left, y, self.left + self.plot_w, y, stroke=GRID)
            self.text(self.left - 8, y + 3.5, fmt.format(t), size=10,
                      anchor="end", fill=MUTED)
        if label:
            self.text(14, self.top + self.plot_h / 2, label, size=11,
                      anchor="middle", rotate=-90)

    def xticks(self, positions, labels, *, size=10, dy=16):
        for pos, lab in zip(positions, labels, strict=True):
            self.text(self.px(pos), self.top + self.plot_h + dy, str(lab),
                      size=size, anchor="middle", fill=MUTED)

    def frame(self):
        self.line(self.left, self.top + self.plot_h,
                  self.left + self.plot_w, self.top + self.plot_h, width=1.2)
        self.line(self.left, self.top, self.left, self.top + self.plot_h, width=1.2)

    def legend(self, entries, *, x=None, y=None):
        x = self.left + 10 if x is None else x
        y = self.top + 14 if y is None else y
        for i, (label, colour) in enumerate(entries):
            yy = y + i * 16
            self.rect(x, yy - 7, 18, 3, fill=colour)
            self.text(x + 24, yy - 1, label, size=10)

    def save(self, name: str, *, title: str = "") -> Path:
        if title:
            head = f'<text x="{self.left}" y="20" font-family="{FONT}" ' \
                   f'font-size="12.5" font-weight="600" fill="{INK}">' \
                   f"{_escape(title)}</text>"
            self.parts.insert(0, head)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
            f'height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
            f'<rect width="{self.w}" height="{self.h}" fill="white"/>'
            + "".join(self.parts)
            + "</svg>"
        )
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.svg"
        path.write_text(svg)
        _to_pdf(path)
        print(f"  wrote {path.relative_to(ROOT)}")
        return path


def _escape(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _to_pdf(svg: Path) -> None:
    """Vector PDF for LaTeX. Silent no-op when the converter is absent."""
    exe = shutil.which("rsvg-convert")
    if not exe:
        return
    pdf = svg.with_suffix(".pdf")
    subprocess.run([exe, "-f", "pdf", "-o", str(pdf), str(svg)], check=False)


# --------------------------------------------------------------------------- #
# Figure 4 -- perception accuracy
# --------------------------------------------------------------------------- #


def figure_pose_error(seeds=range(6)):
    """Per-object pose error against ground truth, measured now."""
    from lang2act.perception import VisionPerception
    from lang2act.robot import Robot
    from lang2act.scene import SceneConfig

    per_object: dict[str, list[float]] = {}
    backend = VisionPerception()
    try:
        for seed in seeds:
            robot = Robot.from_config(SceneConfig(seed=seed))
            report = backend.observe(robot, held=None)
            for name, err in (report.pose_error_m or {}).items():
                per_object.setdefault(name, []).append(err * 1000.0)
    finally:
        backend.close()

    names = sorted(per_object)
    if not names:
        print("  [skip] figure 4: no detections")
        return
    c = Canvas(540, 300)
    hi = max(max(v) for v in per_object.values())
    c.limits(0, len(names), 0, max(8.0, hi * 1.25))
    c.yaxis([0, 2, 4, 6, 8], label="pose error (mm)")

    for i, name in enumerate(names):
        vals = per_object[name]
        mean = float(np.mean(vals))
        colour = SERIES[i % len(SERIES)]
        cx = i + 0.5
        c.rect(c.px(cx) - 26, c.py(mean), 52, c.py(0) - c.py(mean),
               fill=colour, opacity=0.18)
        # Every individual estimate, not just the mean: with 6 points a bar
        # alone hides whether the spread is tight or one outlier carries it.
        for v in vals:
            c.dot(cx + (np.random.RandomState(i).rand() - 0.5) * 0.12, v,
                  fill=colour, r=2.6)
        c.line(c.px(cx) - 26, c.py(mean), c.px(cx) + 26, c.py(mean),
               stroke=colour, width=2.0)
        c.text(c.px(cx), c.py(mean) - 7, f"{mean:.2f}", size=10,
               anchor="middle", fill=colour, weight="600")
    c.xticks([i + 0.5 for i in range(len(names))],
             [n.replace("_", " ") for n in names])
    c.frame()
    n = sum(len(v) for v in per_object.values())
    c.text(c.left, c.h - 8,
           f"{n} estimates over {len(list(seeds))} scenes; grasp tolerance is ~10 mm",
           size=9.5, fill=MUTED)
    c.save("fig4_pose_error", title="Perception accuracy against ground truth")


# --------------------------------------------------------------------------- #
# Figure 5 -- the lighting cliff
# --------------------------------------------------------------------------- #


def figure_lighting_cliff(levels=(1.0, 0.6, 0.4, 0.25, 0.15, 0.05), seeds=(1, 2, 3)):
    """Detections, pose error and hallucinations as the lights go down.

    The point of the figure is that the three curves disagree: detection count
    stays perfect while pose error explodes and phantom objects appear. A
    monitor watching only the count sees nothing wrong.
    """
    from lang2act.perception import Perturbation, VisionPerception
    from lang2act.robot import Robot
    from lang2act.scene import SceneConfig

    found, err, halluc = [], [], []
    for level in levels:
        d = e = h = 0
        expected = 0
        for seed in seeds:
            backend = VisionPerception(
                pert=Perturbation(lighting=level, seed=seed))
            try:
                robot = Robot.from_config(SceneConfig(seed=seed))
                r = backend.observe(robot, held=None)
                errs = list((r.pose_error_m or {}).values())
                d += len(errs)
                expected += len(errs) + len(r.missed or [])
                e = max(e, max(errs) * 1000.0 if errs else 0.0)
                h += len(r.hallucinated or [])
            finally:
                backend.close()
        found.append(d / max(expected, 1))
        err.append(e)
        halluc.append(h)
        print(f"    lighting {level:>4}: detected {d}/{expected}, "
              f"max err {e:6.1f} mm, hallucinated {h}")

    c = Canvas(560, 320, pad=(56, 58, 48, 58))
    xs = list(range(len(levels)))
    c.limits(-0.3, len(levels) - 0.7, 0, 1.05)
    c.yaxis([0, 0.25, 0.5, 0.75, 1.0], label="detected (fraction)",
            fmt="{:.0%}")
    c.path(list(zip(xs, found, strict=True)), stroke=SERIES[0], width=2.4)
    for x, y in zip(xs, found, strict=True):
        c.dot(x, y, fill=SERIES[0])

    # Pose error and hallucinations share the frame on their own normalisation;
    # the shape is the message, so the right-hand scales are annotated on the
    # points rather than drawn as a second axis.
    # Pose error only exists where something was detected. At the darkest
    # setting nothing is found, and drawing that as 0 mm would read as perfect
    # accuracy rather than as no measurement, so the series simply stops.
    peak = max(err) or 1.0
    measured = [(x, v) for x, v, f in zip(xs, err, found, strict=True) if f > 0]
    c.path([(x, min(v / peak, 1.0)) for x, v in measured],
           stroke=SERIES[1], width=2.0, dash="5,3")
    for x, v in measured:
        c.dot(x, min(v / peak, 1.0), fill=SERIES[1], r=2.8)
        c.text(c.px(x), c.py(min(v / peak, 1.0)) - 7, f"{v:.0f} mm",
               size=9, anchor="middle", fill=SERIES[1])
    if measured and measured[-1][0] < xs[-1]:
        gx, gy = measured[-1]
        c.text(c.px(gx) + 14, c.py(min(gy / peak, 1.0)) + 13,
               "no detections beyond here", size=9, fill=MUTED)
    top = max(halluc) or 1
    for x, v in zip(xs, halluc, strict=True):
        if v:
            c.rect(c.px(x) - 9, c.py(v / top * 0.42), 18,
                   c.py(0) - c.py(v / top * 0.42), fill=SERIES[2], opacity=0.33)
            c.text(c.px(x), c.py(v / top * 0.42) - 5, f"{v} phantom",
                   size=9, anchor="middle", fill=SERIES[2])

    c.xticks(xs, [f"{v:g}" for v in levels])
    c.text(c.left + c.plot_w / 2, c.h - 8, "illumination (fraction of nominal)",
           size=10.5, anchor="middle", fill=MUTED)
    c.frame()
    c.legend([("objects detected", SERIES[0]),
              ("max pose error", SERIES[1]),
              ("hallucinated objects", SERIES[2])], x=c.left + 12, y=c.top + 10)
    c.save("fig5_lighting_cliff",
           title="Perception fails loudly before it fails silently")


# --------------------------------------------------------------------------- #
# Figure 6 -- v1 saturation against v2
# --------------------------------------------------------------------------- #


def figure_saturation(v1="v1-mock-oracle", v2="v2-mock-s1"):
    """Per-category success on both sets, with Wilson intervals."""
    def load(run):
        path = ROOT / "results" / run / "summary.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text())["summary"]

    a, b = load(v1), load(v2)
    if a is None or b is None:
        print("  [skip] figure 6: run the two mock evaluations first")
        return

    cats = list(dict.fromkeys(list(a.get("by_category", {}))
                              + list(b.get("by_category", {}))))
    c = Canvas(640, 340, pad=(56, 18, 78, 58))
    c.limits(-0.4, len(cats) - 0.6, 0, 1.06)
    c.yaxis([0, 0.25, 0.5, 0.75, 1.0], label="success rate", fmt="{:.0%}")

    for i, cat in enumerate(cats):
        for j, (summary, colour) in enumerate(((a, SERIES[0]), (b, SERIES[1]))):
            cell = (summary.get("by_category") or {}).get(cat)
            if not cell:
                continue
            rate = cell.get("rate", cell.get("success_rate", 0.0))
            off = (j - 0.5) * 0.34
            x = c.px(i + off)
            c.rect(x - 9, c.py(rate), 18, c.py(0) - c.py(rate),
                   fill=colour, opacity=0.85)
            ci = cell.get("ci") or cell.get("success_ci") or {}
            if ci:
                lo, hi = c.py(ci.get("low", rate)), c.py(ci.get("high", rate))
                c.line(x, lo, x, hi, stroke=INK, width=1.0)
                c.line(x - 4, lo, x + 4, lo, stroke=INK, width=1.0)
                c.line(x - 4, hi, x + 4, hi, stroke=INK, width=1.0)

    for i, cat in enumerate(cats):
        c.text(c.px(i), c.top + c.plot_h + 14, cat.replace("_", " "),
               size=9, anchor="end", fill=MUTED, rotate=-40)
    c.frame()
    # Right-hand side: the new v2-only categories all score zero, so the
    # space above them is the only part of the frame nothing occupies.
    c.legend([(f"v1, 30 commands ({a['success_ci_text']})", SERIES[0]),
              (f"v2, 146 commands ({b['success_ci_text']})", SERIES[1])],
             x=c.left + c.plot_w * 0.52, y=c.top + 22)
    c.save("fig6_saturation",
           title="v1 is saturated; v2 separates again (rule-based control)")


FIGURES = {4: figure_pose_error, 5: figure_lighting_cliff, 6: figure_saturation}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", type=int, action="append",
                    help="figure number; repeatable. Default: all model-free ones")
    args = ap.parse_args(argv)
    wanted = args.only or sorted(FIGURES)
    if not shutil.which("rsvg-convert"):
        print("note: rsvg-convert not found, writing SVG only (no PDF for LaTeX)")
    for n in wanted:
        fn = FIGURES.get(n)
        if fn is None:
            print(f"no figure {n}")
            continue
        print(f"-- figure {n}: {fn.__doc__.splitlines()[0]}")
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
