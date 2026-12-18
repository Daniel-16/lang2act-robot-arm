"""Turn runs into the tables the README and the write-up quote.

Every number in the documentation is produced here from logged runs, so there is
no step where a figure is copied by hand and quietly goes stale.

    python -m lang2act.report pose --seeds 8        # perception accuracy
    python -m lang2act.report collect results/...   # one comparison table
    python -m lang2act.report summary               # every run found, one table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .perception import Perturbation, VisionPerception
from .robot import Robot
from .scene import SceneConfig
from .stats import fmt_mean, mean_ci, two_proportion_p

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPO_ROOT / "results"


# --------------------------------------------------------------------------- #
# Perception accuracy
# --------------------------------------------------------------------------- #


def pose_accuracy_table(seeds: int = 8, *, camera: str = "front") -> str:
    """Per-object pose error against ground truth, over ``seeds`` scenes.

    This is the number that says whether the vision backend is usable at all:
    the grasp postcondition needs both finger pads in contact, so an error much
    over a centimetre stops being a perception result and starts being a
    controller failure.
    """
    errors: dict[str, list[float]] = {}
    missed = 0
    hallucinated = 0
    per_seed: list[tuple[int, float, int, int]] = []

    for seed in range(seeds):
        robot = Robot.from_config(SceneConfig(seed=seed))
        try:
            vp = VisionPerception(camera=camera)
            report = vp.observe(robot)
            vp.close()
            for name, err in report.pose_error_m.items():
                errors.setdefault(name, []).append(err * 1000)
            missed += len(report.missed)
            hallucinated += len(report.hallucinated)
            per_seed.append(
                (
                    seed,
                    report.max_pose_error_m * 1000,
                    len(report.missed),
                    len(report.hallucinated),
                )
            )
        finally:
            robot.close()

    every = [e for v in errors.values() for e in v]
    lines = [
        "## Perception accuracy (vision backend)",
        "",
        f"Colour-threshold detector on a depth-gated workspace volume, `{camera}` camera, "
        f"{seeds} scenes, {len(every)} object estimates.",
        "",
        "| Object | Estimates | Mean error | Max error |",
        "| --- | --- | --- | --- |",
    ]
    for name in sorted(errors):
        vals = errors[name]
        lines.append(
            f"| `{name}` | {len(vals)} | {fmt_mean(vals, 'mm')} | {max(vals):.2f} mm |"
        )
    if every:
        lines.append(
            f"| **all** | {len(every)} | **{fmt_mean(every, 'mm')}** | "
            f"**{max(every):.2f} mm** |"
        )
    lines += [
        "",
        f"- Missed detections: **{missed}** over {seeds} scenes",
        f"- Hallucinated detections: **{hallucinated}** over {seeds} scenes",
        "",
        "Regions (the bowl) are static scene furniture with a known pose and are "
        "never scored here: claiming detection accuracy for them would be a lie.",
        "",
    ]
    return "\n".join(lines)


def robustness_table(axis: str, *, seeds: int = 4) -> str:
    """Detection quality as one perturbation axis is swept.

    Reported as a curve rather than a point, because a single clean number says
    nothing about where the detector breaks -- and it does break, sharply.
    """
    from .perception import ROBUSTNESS_SWEEPS

    if axis not in ROBUSTNESS_SWEEPS:
        raise SystemExit(f"unknown axis {axis!r}; choose from {list(ROBUSTNESS_SWEEPS)}")

    lines = [
        f"### Robustness: `{axis}`",
        "",
        "| Magnitude | Detected / expected | Mean error | Missed | Hallucinated |",
        "| --- | --- | --- | --- | --- |",
    ]
    for pert in ROBUSTNESS_SWEEPS[axis]:
        found = expected = missed = hallu = 0
        errs: list[float] = []
        for seed in range(seeds):
            cfg = SceneConfig(seed=seed)
            if pert.distractors:
                extra = ("yellow", "purple", "orange")[: pert.distractors]
                cfg = SceneConfig(seed=seed, cube_colors=("red", "green", "blue") + extra)
            robot = Robot.from_config(cfg)
            try:
                vp = VisionPerception(pert=Perturbation(**{**pert.as_dict(), "seed": seed}))
                rep = vp.observe(robot)
                vp.close()
                expected += len(robot.info.cubes)
                found += len(rep.pose_error_m)
                missed += len(rep.missed)
                hallu += len(rep.hallucinated)
                errs += [v * 1000 for v in rep.pose_error_m.values()]
            finally:
                robot.close()
        mag = getattr(pert, axis.replace("camera_jitter", "camera_jitter_m")
                      .replace("depth_noise", "depth_noise_m"), None)
        if mag is None:
            mag = pert.label
        err = f"{mean_ci(errs)[0]:.2f} mm" if errs else "--"
        lines.append(f"| {mag} | {found}/{expected} | {err} | {missed} | {hallu} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Reading runs back
# --------------------------------------------------------------------------- #


def load_summary(path: Path) -> dict[str, Any] | None:
    """Read one run's ``summary.json``; ``path`` may be the run dir or the file."""
    path = Path(path)
    if path.is_dir():
        path = path / "summary.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return payload.get("summary")


def find_runs(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Every run under ``root`` that has a readable summary, oldest first."""
    out: list[tuple[Path, dict[str, Any]]] = []
    for candidate in sorted(Path(root).rglob("summary.json")):
        summary = load_summary(candidate)
        if summary:
            out.append((candidate.parent, summary))
    return out


def comparison_table(summaries: list[dict[str, Any]], *, baseline: int = 0) -> str:
    """Conditions side by side, with a significance test against the baseline."""
    if not summaries:
        return "_no runs found_\n"
    base = summaries[baseline]
    lines = [
        "| Condition | Episodes | Success (95% CI) | Progress | Plan validity | "
        "Planning latency | vs baseline |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, s in enumerate(summaries):
        if i == baseline:
            verdict = "_baseline_"
        else:
            pv = two_proportion_p(
                s["passed"], s["episodes"], base["passed"], base["episodes"]
            )
            delta = (s["success_rate"] - base["success_rate"]) * 100
            verdict = (
                f"{delta:+.1f} pts, p={pv:.3f} "
                f"({'**significant**' if pv < 0.05 else 'n.s.'})"
            )
        lines.append(
            f"| {s.get('condition', '?')} | {s['episodes']} | "
            f"{s.get('success_ci_text', '')} | {s.get('mean_progress', 0) * 100:.0f}% | "
            f"{s.get('plan_validity_rate', 0) * 100:.0f}% | "
            f"{s.get('mean_plan_latency_s', 0)} s | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def category_table(summaries: list[dict[str, Any]]) -> str:
    """Per-category success for several conditions, one column each."""
    if not summaries:
        return ""
    cats: list[str] = []
    for s in summaries:
        for c in s.get("by_category", {}):
            if c not in cats:
                cats.append(c)
    header = "| Category | " + " | ".join(s.get("condition", "?") for s in summaries) + " |"
    rule = "| --- " * (len(summaries) + 1) + "|"
    lines = [header, rule]
    for cat in cats:
        cells = []
        for s in summaries:
            entry = s.get("by_category", {}).get(cat)
            cells.append(entry["ci_text"] if entry else "--")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def summary_index(root: Path) -> str:
    """One row per run on disk -- what has actually been measured so far."""
    runs = find_runs(root)
    if not runs:
        return "_no runs on disk_\n"
    lines = [
        "| Run | Condition | Episodes | Success (95% CI) | Wall time |",
        "| --- | --- | --- | --- | --- |",
    ]
    for path, s in runs:
        lines.append(
            f"| `{path.relative_to(root)}` | {s.get('condition', '?')} | "
            f"{s['episodes']} | {s.get('success_ci_text', '')} | "
            f"{s.get('wall_time_s', 0)} s |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m lang2act.report",
        description="Build the result tables the README and write-up quote.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pose", help="perception accuracy against ground truth")
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--camera", default="front")
    sp.add_argument("--sweeps", action="store_true", help="also sweep every robustness axis")
    sp.add_argument("--out", type=Path, default=None)

    sc = sub.add_parser("collect", help="comparison table from several run directories")
    sc.add_argument("runs", nargs="+", type=Path)
    sc.add_argument("--out", type=Path, default=None)
    sc.add_argument("--categories", action="store_true", help="also a per-category table")

    si = sub.add_parser("summary", help="index every run found on disk")
    si.add_argument("--root", type=Path, default=DEFAULT_RESULTS)
    si.add_argument("--out", type=Path, default=None)

    args = p.parse_args(argv)

    if args.cmd == "pose":
        text = pose_accuracy_table(args.seeds, camera=args.camera)
        if args.sweeps:
            from .perception import ROBUSTNESS_SWEEPS

            text += "\n" + "\n".join(robustness_table(a) for a in ROBUSTNESS_SWEEPS)
    elif args.cmd == "collect":
        summaries = []
        for run in args.runs:
            s = load_summary(run)
            if s is None:
                print(f"warning: no summary in {run}", file=sys.stderr)
                continue
            summaries.append(s)
        text = comparison_table(summaries)
        if args.categories:
            text += "\n" + category_table(summaries)
    else:
        text = summary_index(args.root)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
