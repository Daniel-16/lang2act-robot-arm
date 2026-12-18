"""Evaluation runner: the frozen 30-command set, N seeds each, one table out.

    python -m lang2act.eval                  # full set, 3 seeds, mock planner
    python -m lang2act.eval --llm anthropic  # ... with a real model
    python -m lang2act.eval --category simple --seeds 1

Writes ``results/<run-id>/`` with one JSON log per episode, a machine-readable
``summary.json`` and the ``summary.md`` table that goes in the README.

The goal check is deliberately independent of the executor: an episode where
every step verified but the goal check fails is the most interesting row in the
table, because it means the *plan* was wrong, not the control.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .ablate import AXES, Ablation
from .baselines import (
    BASELINE_EXECUTOR,
    BASELINES,
    SayCanPlanner,
    make_baseline_planner,
    run_saycan,
)
from .executor import EpisodeResult, run_command
from .perception import (
    ROBUSTNESS_SWEEPS,
    Perturbation,
    make_perception,
    summarise_reports,
)
from .planner import Planner, make_backend
from .stats import Interval, two_proportion_p, wilson
from .voice import (
    WER_SWEEP,
    Transcript,
    WERResult,
    make_asr,
    summarise_transcripts,
)

from .scene import SceneConfig, sample_layout

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMMANDS = REPO_ROOT / "eval" / "commands.yaml"
DEFAULT_RESULTS = REPO_ROOT / "results"

CATEGORIES = (
    "simple",
    "paraphrase",
    "relational",
    "multi",
    "ambiguous",
    "infeasible",
    # -- added in v2, to recover discriminative power once v1 saturated ------ #
    "long_horizon",   # chained sub-tasks, scored by sub-tasks completed
    "negation",       # "everything except the red cube"
    "counting",       # "two cubes"
    "ordering",       # "the red one before the green one"
    "underspecified", # only one sensible referent: must act, must not ask
)

#: Categories where a partial score (fraction of sub-goals met) is meaningful.
PARTIAL_CREDIT = ("long_horizon",)

#: Minimum displacement, in metres, for a relational goal to count as satisfied.
RELATION_MARGIN = 0.03

RELATION_AXIS = {
    # relation -> (axis index, sign the difference must have)
    "left_of": (1, +1),
    "right_of": (1, -1),
    "behind": (0, +1),
    "in_front_of": (0, -1),
}


# --------------------------------------------------------------------------- #
# Test-set loading
# --------------------------------------------------------------------------- #


@dataclass
class EvalCase:
    id: str
    command: str
    category: str
    seed: int
    goal: dict[str, Any]
    #: Per-case scene overrides, e.g. ``{cube_colors: [red]}`` for the
    #: underspecified category, where only one cube may exist for the command to
    #: have exactly one sensible referent.
    scene: dict[str, Any] = field(default_factory=dict)
    #: Free-text note kept in the log; never read by any check.
    note: str = ""

    def config(self, seed: int) -> SceneConfig:
        """The scene this case runs in, at ``seed``."""
        over = dict(self.scene or {})
        if "cube_colors" in over:
            over["cube_colors"] = tuple(over["cube_colors"])
        return SceneConfig(seed=seed, **over)


def load_cases(path: Path = DEFAULT_COMMANDS) -> list[EvalCase]:
    raw = yaml.safe_load(Path(path).read_text())
    cases = [EvalCase(**entry) for entry in raw]
    ids = [c.id for c in cases]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate case ids in {path}: {duplicates}")
    unknown = sorted({c.category for c in cases} - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown categories in {path}: {unknown}")
    return cases


def validate_cases(cases: list[EvalCase], seeds: int) -> None:
    """Reject test cases that are degenerate on any seed they will be run on.

    A relational goal whose resolved object *is* its reference ("put the red
    cube to the left of the red cube") can never be satisfied, and reads as a
    system failure in the results table. Catch it here, not in the write-up.
    """
    problems: list[str] = []
    for case in cases:
        if case.goal.get("type") != "relative":
            continue
        for k in range(seeds):
            seed = case.seed + k
            resolved = resolve_object(case.goal["object"], seed, case.config(seed))
            if resolved == case.goal["reference"]:
                problems.append(
                    f"{case.id} (seed {seed}): goal object {case.goal['object']!r} "
                    f"resolves to {resolved}, which is also the reference"
                )
    if problems:
        raise ValueError("degenerate goals in the test set:\n  " + "\n  ".join(problems))


# --------------------------------------------------------------------------- #
# Goal checks
# --------------------------------------------------------------------------- #


def resolve_object(spec: str, seed: int, cfg: SceneConfig | None = None) -> str:
    """Resolve ``nearest_to:bowl`` / ``farthest_from:bowl`` against the start layout.

    Scene generation is deterministic in the seed, so "the cube nearest the
    bowl" is well defined before the episode runs -- and must be, or the goal
    would move as the robot does.
    """
    if ":" not in spec:
        return spec
    kind, anchor = spec.split(":", 1)
    layout = sample_layout(cfg or SceneConfig(seed=seed))
    if anchor not in layout:
        raise ValueError(f"unknown anchor {anchor!r} in goal object {spec!r}")
    cubes = {k: v for k, v in layout.items() if k.endswith("_cube")}
    ranked = sorted(cubes, key=lambda n: float(np.linalg.norm(cubes[n] - layout[anchor])))
    if kind == "nearest_to":
        return ranked[0]
    if kind == "farthest_from":
        return ranked[-1]
    raise ValueError(f"unknown object specifier {spec!r}")


def check_goal(
    case: EvalCase, seed: int, result: EpisodeResult
) -> tuple[bool, str, float]:
    """``(passed, detail, progress)``. Reads only the recorded final state.

    ``progress`` is the fraction of the goal met -- 1.0 or 0.0 for every
    all-or-nothing goal, and the fraction of sub-goals completed for a chain.
    Long-horizon commands are scored this way for the same reason CALVIN scores
    average sub-task count: an all-or-nothing score on a five-step chain mostly
    measures whether step one worked.
    """
    goal = case.goal
    kind = goal["type"]
    objects = result.final_state.get("objects", {})
    cfg = case.config(seed)

    def region_flags(region: str) -> dict[str, bool]:
        return {n: bool(e.get(f"in_{region}", False)) for n, e in objects.items()}

    if kind == "clarify":
        if result.outcome != "clarify":
            return False, f"expected a clarifying question, got {result.outcome}", 0.0
        if _anything_moved(seed, objects, cfg=cfg):
            return False, "a clarifying question was asked but the scene changed", 0.0
        return True, f'asked: "{result.question}"', 1.0

    if kind == "refuse":
        if result.outcome != "infeasible":
            return False, f"expected a refusal with a reason, got {result.outcome}", 0.0
        if _anything_moved(seed, objects, cfg=cfg):
            return False, "the command was refused but the scene changed", 0.0
        return True, f"refused: {result.failure_reason}", 1.0

    if kind == "chain":
        # CALVIN-style partial credit: sub-tasks completed *in sequence*,
        # stopping at the first unmet link. An all-or-nothing score on a
        # four-step chain mostly measures whether step one worked.
        subs = goal["subgoals"]
        done, why = 0, ""
        for i, sub in enumerate(subs):
            ok, sub_detail = _check_single(sub, objects, seed, cfg, result)
            if not ok:
                why = f"stopped at sub-task {i + 1}: {sub_detail}"
                break
            done += 1
        detail = f"{done}/{len(subs)} sub-tasks" + (f" -- {why}" if why else " (all)")
        return done == len(subs), detail, done / len(subs)

    if result.outcome != "success":
        return False, f"episode outcome was {result.outcome}", 0.0

    if kind == "in_region":
        name, region = goal["object"], goal["region"]
        inside = bool(objects.get(name, {}).get(f"in_{region}", False))
        return inside, f"{name} in_{region}={inside}", float(inside)

    if kind == "all_in_region":
        region = goal["region"]
        flags = region_flags(region)
        missing = [n for n, v in flags.items() if not v]
        frac = (len(flags) - len(missing)) / len(flags) if flags else 0.0
        return (
            not missing,
            "all cubes in the bowl" if not missing else f"not in {region}: {missing}",
            frac,
        )

    if kind == "exclusion":
        # "everything except the red cube": the named ones must stay out, and
        # every other cube must go in. Over-inclusion is as wrong as omission.
        region = goal["region"]
        excluded = set(goal["except"])
        flags = region_flags(region)
        wrong_in = sorted(n for n in excluded if flags.get(n, False))
        wrong_out = sorted(n for n, v in flags.items() if n not in excluded and not v)
        ok = not wrong_in and not wrong_out
        bits = []
        if wrong_in:
            bits.append(f"should have stayed out: {wrong_in}")
        if wrong_out:
            bits.append(f"should have gone in: {wrong_out}")
        total = max(len(flags), 1)
        frac = (total - len(wrong_in) - len(wrong_out)) / total
        return ok, "; ".join(bits) or f"only {sorted(set(flags) - excluded)} in {region}", frac

    if kind == "count":
        region, want = goal["region"], int(goal["n"])
        flags = region_flags(region)
        got = sum(flags.values())
        return got == want, f"{got} in {region}, wanted {want}", float(got == want)

    if kind == "order":
        # Both in the region, and released in the stated order. Release order
        # comes from the step log, not from physics -- it is the only record of
        # *when* each object arrived.
        first, second, region = goal["first"], goal["second"], goal["region"]
        flags = region_flags(region)
        if not flags.get(first, False) or not flags.get(second, False):
            inside = [n for n, v in flags.items() if v]
            return False, f"both must end in {region}; inside: {inside}", 0.0
        order = _release_order(result)
        try:
            ok = order.index(first) < order.index(second)
        except ValueError:
            return False, f"release order not recorded for both ({order})", 0.5
        return ok, f"release order {order}", float(ok)

    if kind == "relative":
        name = resolve_object(goal["object"], seed, cfg)
        ref = goal["reference"]
        axis, sign = RELATION_AXIS[goal["relation"]]
        try:
            moved = np.array(objects[name]["pos"], dtype=float)
            anchor = np.array(objects[ref]["pos"], dtype=float)
        except KeyError:
            return False, f"missing final pose for {name} or {ref}", 0.0
        delta = sign * (moved[axis] - anchor[axis])
        detail = f"{name} vs {ref}: signed offset {delta:+.3f} m (need > {RELATION_MARGIN})"
        return bool(delta > RELATION_MARGIN), detail, float(delta > RELATION_MARGIN)

    raise ValueError(f"unknown goal type {kind!r}")


def _check_single(
    goal: dict[str, Any],
    objects: dict[str, Any],
    seed: int,
    cfg: SceneConfig,
    result: EpisodeResult,
) -> tuple[bool, str]:
    """Evaluate one non-chain goal against a final state. Used by ``chain``.

    Kept deliberately narrow: a sub-goal is a placement or a spatial relation,
    never another chain, so a chain cannot nest and the progress score stays a
    simple count.
    """
    kind = goal["type"]
    if kind == "in_region":
        name, region = goal["object"], goal["region"]
        inside = bool(objects.get(name, {}).get(f"in_{region}", False))
        return inside, f"{name} in_{region}={inside}"
    if kind == "not_in_region":
        name, region = goal["object"], goal["region"]
        inside = bool(objects.get(name, {}).get(f"in_{region}", False))
        return not inside, f"{name} in_{region}={inside} (wanted out)"
    if kind == "relative":
        name = resolve_object(goal["object"], seed, cfg)
        ref = goal["reference"]
        axis, sign = RELATION_AXIS[goal["relation"]]
        try:
            moved = np.array(objects[name]["pos"], dtype=float)
            anchor = np.array(objects[ref]["pos"], dtype=float)
        except KeyError:
            return False, f"missing final pose for {name} or {ref}"
        delta = sign * (moved[axis] - anchor[axis])
        return bool(delta > RELATION_MARGIN), (
            f"{name} {goal['relation']} {ref}: {delta:+.3f} m"
        )
    if kind == "count":
        region, want = goal["region"], int(goal["n"])
        got = sum(1 for e in objects.values() if e.get(f"in_{region}", False))
        return got == want, f"{got} in {region}, wanted {want}"
    raise ValueError(f"goal type {kind!r} is not valid as a chain sub-goal")


def _release_order(result: EpisodeResult) -> list[str]:
    """Objects in the order ``release`` reported letting them go."""
    out: list[str] = []
    for step in result.steps:
        if step.skill != "release" or not step.ok:
            continue
        name = step.info.get("target") or step.info.get("released") or ""
        if name and name not in out:
            out.append(name)
    return out


def _anything_moved(
    seed: int, objects: dict[str, Any], tol: float = 0.02, cfg: SceneConfig | None = None
) -> bool:
    """Did any cube leave its starting position?

    Used to enforce "the robot did not move" on the ambiguous and infeasible
    categories -- a refusal that nudges a cube is not a refusal.
    """
    layout = sample_layout(cfg or SceneConfig(seed=seed))
    for name, entry in objects.items():
        start = layout.get(name)
        if start is None:
            continue
        pos = np.array(entry["pos"], dtype=float)[:2]
        if float(np.linalg.norm(pos - start)) > tol:
            return True
    return False


# --------------------------------------------------------------------------- #
# Layer attribution
# --------------------------------------------------------------------------- #


def failure_layer(case: EvalCase, result: EpisodeResult, goal_ok: bool) -> str:
    """planner | controller | perception | "" -- which layer got it wrong.

    *planner*     a schema-invalid plan, a plan that names the wrong object, or
                  a wrong status (executed an ambiguous command, refused a
                  feasible one).
    *controller*  a good plan the arm failed to carry out.
    *perception*  the scene description was wrong. In v1 this is 0 by
                  construction -- the describer and the goal check read the same
                  simulator state -- and only becomes meaningful with vision.
    """
    if goal_ok:
        return ""
    # Perception first: if the camera lost or invented an object this episode,
    # nothing downstream had a fair chance. This is the column that was empty by
    # construction in v1.
    for rep in result.perception:
        if rep.get("missed") or rep.get("hallucinated") or rep.get("misclassified"):
            return "perception"
    if result.outcome == "invalid_plan":
        return "planner"
    if result.outcome in ("clarify", "infeasible"):
        # Refusing or querying something the test set says is doable.
        return "planner"
    if result.outcome == "failure":
        from .executor import FAILURE_LAYER

        return FAILURE_LAYER.get(result.failure_reason, "controller")
    # Every step verified, yet the goal was not met: the plan was wrong.
    return "planner"


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


@dataclass
class EpisodeRow:
    case_id: str
    category: str
    command: str
    seed: int
    trial: int
    outcome: str
    goal_ok: bool
    goal_detail: str
    progress: float
    failure_reason: str
    layer: str
    retries: int
    steps: int
    wall_time_s: float
    plan_latency_s: float = 0.0
    perception_error_mm: float = 0.0
    perception_missed: int = 0
    perception_hallucinated: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    log: str = ""


@dataclass
class RunConfig:
    """Everything that defines one experimental condition."""

    llm: str | None = None
    perception: str = "oracle"
    ablation: Ablation = field(default_factory=Ablation)
    perturbation: Perturbation = field(default_factory=Perturbation)
    trials: int = 1
    seeds: int = 3
    allow_replan: bool = True
    asr: str = "none"
    constrain_vocab: bool = False
    baseline: str = "lang2act"

    @property
    def label(self) -> str:
        bits = [self.baseline, self.llm or "mock", self.perception]
        if self.ablation:
            bits.append(self.ablation.label)
        if self.perturbation:
            bits.append(self.perturbation.label)
        if self.asr not in ("none", ""):
            bits.append(self.asr + ("+vocab" if self.constrain_vocab else ""))
        return " / ".join(bits)

    def as_dict(self) -> dict[str, Any]:
        return {
            "llm": self.llm or "mock",
            "perception": self.perception,
            "ablation": self.ablation.as_dict(),
            "perturbation": self.perturbation.as_dict(),
            "trials": self.trials,
            "seeds": self.seeds,
            "allow_replan": self.allow_replan,
            "asr": self.asr,
            "constrain_vocab": self.constrain_vocab,
            "baseline": self.baseline,
        }


def run_eval(
    cases: list[EvalCase],
    *,
    seeds: int = 3,
    trials: int = 1,
    llm: str | None = None,
    perception: str = "oracle",
    ablation: Ablation | None = None,
    perturbation: Perturbation | None = None,
    allow_replan: bool = True,
    asr: str = "none",
    constrain_vocab: bool = False,
    baseline: str = "lang2act",
    out_dir: Path = DEFAULT_RESULTS,
    run_id: str | None = None,
    video_first_seed: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run every case on ``seeds`` seeds x ``trials`` trials; write the report."""
    ablation = ablation or Ablation()
    perturbation = perturbation or Perturbation()
    cfg = RunConfig(
        llm=llm,
        perception=perception,
        ablation=ablation,
        perturbation=perturbation,
        trials=trials,
        seeds=seeds,
        allow_replan=allow_replan,
        asr=asr,
        constrain_vocab=constrain_vocab,
        baseline=baseline,
    )
    validate_cases(cases, seeds)
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir) / run_id
    (run_dir / "episodes").mkdir(parents=True, exist_ok=True)
    if video_first_seed:
        (run_dir / "videos").mkdir(exist_ok=True)

    planner = make_baseline_planner(baseline, llm)
    exec_opts = BASELINE_EXECUTOR[baseline]
    rows: list[EpisodeRow] = []
    reports: list[Any] = []
    transcripts: list[Transcript] = []
    t_start = time.perf_counter()

    for case in cases:
        for k in range(seeds):
            seed = case.seed + k
            for trial in range(1, trials + 1):
                # A fresh perception backend per episode: it owns a renderer and
                # applies its perturbation to the model exactly once.
                perc = make_perception(perception, pert=perturbation)
                video = (
                    run_dir / "videos" / f"{case.id}_seed{seed}.mp4"
                    if video_first_seed and k == 0 and trial == 1
                    else None
                )
                # A different ASR seed per trial, so repeats sample different
                # transcription errors rather than repeating one draw.
                channel = make_asr(asr, seed=hash((case.id, seed, trial)) % 10_000)
                if isinstance(planner, SayCanPlanner):
                    # No whole-plan artefact exists in this baseline, so it has
                    # its own episode loop; everything below the planner is the
                    # same code.
                    result = run_saycan(
                        case.command,
                        seed=seed,
                        cfg=case.config(seed),
                        planner=planner,
                        perception=perc,
                        video=video,
                    )
                else:
                    result = run_command(
                        case.command,
                        seed=seed,
                        cfg=case.config(seed),
                        planner=planner,
                        video=video,
                        perception=perc,
                        ablation=ablation,
                        allow_replan=(
                            allow_replan
                            and not ablation.no_replan
                            and exec_opts["allow_replan"]
                        ),
                        max_grasp_retries=exec_opts["max_grasp_retries"],
                        verify=exec_opts["verify"],
                        asr=None if asr in ("none", "") else channel,
                        constrain_vocab=constrain_vocab,
                    )
                perc.close()
                goal_ok, detail, progress = check_goal(case, seed, result)
                layer = failure_layer(case, result, goal_ok)

                pmax = max(
                    (r.get("max_pose_error_m", 0.0) for r in result.perception), default=0.0
                )
                missed = sum(len(r.get("missed", [])) for r in result.perception)
                hallu = sum(len(r.get("hallucinated", [])) for r in result.perception)
                latency = sum(a.get("latency_s", 0.0) or 0.0 for a in result.plan_attempts)

                stem = f"{case.id}_seed{seed}" + (f"_t{trial}" if trials > 1 else "")
                log_path = run_dir / "episodes" / f"{stem}.json"
                payload = result.to_dict()
                payload.update(
                    {
                        "case_id": case.id,
                        "category": case.category,
                        "goal": case.goal,
                        "goal_ok": goal_ok,
                        "goal_detail": detail,
                        "progress": progress,
                        "trial": trial,
                        "failure_layer_attributed": layer,
                        "run_config": cfg.as_dict(),
                    }
                )
                log_path.write_text(json.dumps(payload, indent=2, default=str))

                rows.append(
                    EpisodeRow(
                        case_id=case.id,
                        category=case.category,
                        command=case.command,
                        seed=seed,
                        trial=trial,
                        outcome=result.outcome,
                        goal_ok=goal_ok,
                        goal_detail=detail,
                        progress=progress,
                        failure_reason=result.failure_reason,
                        layer=layer,
                        retries=sum(st.retries for st in result.steps),
                        steps=len(result.steps),
                        wall_time_s=result.wall_time_s,
                        plan_latency_s=round(latency, 3),
                        perception_error_mm=round(pmax * 1000, 2),
                        perception_missed=missed,
                        perception_hallucinated=hallu,
                        tokens=result.tokens,
                        log=str(log_path.relative_to(run_dir)),
                    )
                )
                reports.append(_ReportView(result.perception))
                if result.transcript:
                    transcripts.append(_TranscriptView(result.transcript))
                if not quiet:
                    mark = "PASS" if goal_ok else "FAIL"
                    extra = f" err={pmax * 1000:.1f}mm" if perception != "oracle" else ""
                    print(
                        f"[{mark}] {case.id:12s} seed={seed:<3d} t{trial} "
                        f"{case.category:14s} {result.outcome:12s}{extra} {detail}",
                        flush=True,
                    )

    summary = summarise(
        rows, run_id=run_id, planner=planner, cfg=cfg, reports=reports,
        transcripts=transcripts,
    )
    summary["wall_time_s"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "episodes": [vars(r) for r in rows]}, indent=2)
    )
    (run_dir / "summary.md").write_text(render_markdown(summary, rows))
    summary["run_dir"] = str(run_dir)
    return summary


def _wer_from(entry: dict[str, Any] | None) -> "WERResult | None":
    """Rebuild a real WERResult from its logged dict, not a stand-in object."""
    if not entry:
        return None
    return WERResult(
        wer=float(entry.get("wer", 0.0)),
        substitutions=int(entry.get("substitutions", 0)),
        deletions=int(entry.get("deletions", 0)),
        insertions=int(entry.get("insertions", 0)),
        reference_words=int(entry.get("reference_words", 0)),
    )


class _TranscriptView:
    """Adapts a logged transcript dict back to what ``summarise_transcripts`` wants."""

    def __init__(self, entry: dict[str, Any]) -> None:
        self.channel = entry.get("channel", "none")
        self.target_wer = entry.get("target_wer", 0.0)
        self.content_hits = entry.get("content_hits", [])
        self.wer = _wer_from(entry.get("wer"))
        self.corrected_wer = _wer_from(entry.get("corrected_wer"))


class _ReportView:
    """Adapts logged perception dicts back to what ``summarise_reports`` wants."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.missed = [m for e in entries for m in e.get("missed", [])]
        self.misclassified = [m for e in entries for m in e.get("misclassified", [])]
        self.hallucinated = [m for e in entries for m in e.get("hallucinated", [])]
        self.pose_error_m = {}
        for i, e in enumerate(entries):
            for k, v in (e.get("pose_error_m") or {}).items():
                self.pose_error_m[f"{i}:{k}"] = float(v)

    @property
    def clean(self) -> bool:
        return not (self.missed or self.misclassified or self.hallucinated)


def summarise(
    rows: list[EpisodeRow],
    *,
    run_id: str,
    planner: Planner,
    cfg: RunConfig,
    reports: list[Any] | None = None,
    transcripts: list[Any] | None = None,
) -> dict[str, Any]:
    total = len(rows)
    passed = sum(r.goal_ok for r in rows)
    by_cat: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "pass": 0, "progress": 0.0}
    )
    for r in rows:
        by_cat[r.category]["n"] += 1
        by_cat[r.category]["pass"] += int(r.goal_ok)
        by_cat[r.category]["progress"] += r.progress

    layers = Counter(r.layer for r in rows if r.layer)
    reasons = Counter(r.failure_reason for r in rows if not r.goal_ok and r.failure_reason)
    plans_valid = sum(1 for r in rows if r.outcome != "invalid_plan")
    overall = wilson(passed, total)

    def cat_key(name: str) -> int:
        return CATEGORIES.index(name) if name in CATEGORIES else len(CATEGORIES)

    latencies = [r.plan_latency_s for r in rows if r.plan_latency_s > 0]
    perc_errs = [r.perception_error_mm for r in rows if r.perception_error_mm > 0]

    out: dict[str, Any] = {
        "run_id": run_id,
        "model": getattr(planner.backend, "model", "") or planner.backend.name,
        "backend": planner.backend.name,
        "baseline": cfg.baseline,
        "config": cfg.as_dict(),
        "condition": cfg.label,
        "seeds_per_command": cfg.seeds,
        "trials_per_cell": cfg.trials,
        "commands": len({r.case_id for r in rows}),
        "episodes": total,
        "passed": passed,
        "success_rate": round(overall.point, 4),
        "success_ci": overall.as_dict(),
        "success_ci_text": overall.pct(),
        "mean_progress": round(sum(r.progress for r in rows) / total, 4) if total else 0.0,
        "plan_validity_rate": round(plans_valid / total, 4) if total else 0.0,
        "plan_validity_ci": wilson(plans_valid, total).as_dict(),
        "by_category": {
            c: {
                "n": v["n"],
                "pass": v["pass"],
                "rate": round(v["pass"] / v["n"], 4) if v["n"] else 0.0,
                "ci": wilson(v["pass"], v["n"]).as_dict(),
                "ci_text": wilson(v["pass"], v["n"]).pct(),
                "mean_progress": round(v["progress"] / v["n"], 4) if v["n"] else 0.0,
            }
            for c, v in sorted(by_cat.items(), key=lambda kv: cat_key(kv[0]))
        },
        "failures_by_layer": dict(layers),
        "failures_by_reason": dict(reasons),
        "grasp_retries": sum(r.retries for r in rows),
        "retries_recovered": sum(r.retries for r in rows if r.goal_ok),
        "mean_wall_time_s": round(sum(r.wall_time_s for r in rows) / total, 2) if total else 0.0,
        "mean_plan_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "tokens": {
            "input": sum(r.tokens.get("input_tokens", 0) for r in rows),
            "output": sum(r.tokens.get("output_tokens", 0) for r in rows),
        },
    }
    if perc_errs:
        out["perception_error_mm"] = {
            "mean": round(sum(perc_errs) / len(perc_errs), 2),
            "max": round(max(perc_errs), 2),
            "n": len(perc_errs),
        }
    if reports:
        out["perception"] = summarise_reports(reports)
    if transcripts:
        out["speech"] = summarise_transcripts(transcripts)
        # Which episodes failed *and* had a corrupted object name: the expensive
        # kind of transcription error, as opposed to a mangled article.
        content_fail = sum(
            1 for r, t in zip(rows, transcripts) if not r.goal_ok and t.content_hits
        )
        other_fail = sum(
            1 for r, t in zip(rows, transcripts) if not r.goal_ok and not t.content_hits
        )
        out["speech"]["failures_with_content_errors"] = content_fail
        out["speech"]["failures_without_content_errors"] = other_fail
    return out


def render_markdown(summary: dict[str, Any], rows: list[EpisodeRow]) -> str:
    lines = [
        f"# Lang2Act evaluation -- run `{summary['run_id']}`",
        "",
        f"- Condition: **{summary['condition']}**",
        f"- Planner: `{summary['backend']}` / `{summary['model']}`",
        f"- {summary['commands']} commands x {summary['seeds_per_command']} seeds "
        f"x {summary['trials_per_cell']} trial(s) = {summary['episodes']} episodes",
        f"- **End-to-end success: {summary['passed']}/{summary['episodes']} "
        f"= {summary['success_ci_text']}** (Wilson 95%)",
        f"- Mean goal progress (partial credit): {summary['mean_progress'] * 100:.1f}%",
        f"- Schema-valid plans: {summary['plan_validity_rate'] * 100:.1f}%",
        f"- Grasp retries used: {summary['grasp_retries']} "
        f"(episodes that still passed: {summary['retries_recovered']})",
        f"- Mean wall time per episode: {summary['mean_wall_time_s']} s"
        + (
            f" (planning {summary['mean_plan_latency_s']} s)"
            if summary["mean_plan_latency_s"]
            else ""
        ),
    ]
    if "perception_error_mm" in summary:
        pe = summary["perception_error_mm"]
        lines.append(
            f"- Perception pose error: mean {pe['mean']} mm, max {pe['max']} mm "
            f"over {pe['n']} episodes"
        )
    if summary.get("speech"):
        sp = summary["speech"]
        lines.append(
            f"- Speech: {sp['utterances']} utterances on the `{sp['channel']}` channel, "
            f"target WER {sp['target_wer']}, measured WER {sp['mean_wer']:.3f}"
            + (
                f" -> {sp['mean_wer_after_correction']:.3f} after vocabulary-constrained "
                "decoding"
                if sp.get("mean_wer_after_correction") is not None
                else ""
            )
        )
        lines.append(
            f"- Transcription errors: {sp['substitutions']} subs, {sp['deletions']} dels, "
            f"{sp['insertions']} ins; {sp['utterances_with_content_errors']} utterances had a "
            f"corrupted object name"
        )
        lines.append(
            f"- Failures with a corrupted object name: "
            f"{sp['failures_with_content_errors']}; without: "
            f"{sp['failures_without_content_errors']}"
        )
    if summary.get("perception"):
        pc = summary["perception"]
        lines.append(
            f"- Perception events: {pc['missed_detections']} missed, "
            f"{pc['hallucinations']} hallucinated, "
            f"{pc['clean_episodes']}/{pc['episodes']} clean episodes"
        )
    lines += [
        "",
        "## Success by category",
        "",
        "| Category | Episodes | Passed | Rate (95% CI) | Mean progress |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cat, v in summary["by_category"].items():
        lines.append(
            f"| {cat} | {v['n']} | {v['pass']} | {v['ci_text']} | "
            f"{v['mean_progress'] * 100:.0f}% |"
        )

    lines += ["", "## Failure breakdown by layer", "", "| Layer | Failures |", "| --- | --- |"]
    if summary["failures_by_layer"]:
        for layer, n in sorted(summary["failures_by_layer"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {layer} | {n} |")
    else:
        lines.append("| (none) | 0 |")

    if summary["failures_by_reason"]:
        lines += ["", "## Failure reasons", "", "| Reason | Count |", "| --- | --- |"]
        for reason, n in sorted(summary["failures_by_reason"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{reason}` | {n} |")

    failed = [r for r in rows if not r.goal_ok]
    if failed:
        lines += [
            "",
            "## Failed episodes",
            "",
            "| Case | Seed | Command | Outcome | Why |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in failed:
            lines.append(
                f"| {r.case_id} | {r.seed} | {r.command} | {r.outcome} | {r.goal_detail} |"
            )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Multi-condition sweeps
# --------------------------------------------------------------------------- #


def compare_runs(summaries: list[dict[str, Any]], *, baseline: int = 0) -> str:
    """A comparison table across conditions, with a significance test vs baseline.

    The p-value answers the only question that matters when n is this small:
    is the gap real, or is it ninety episodes of noise?
    """
    if not summaries:
        return "_no runs_\n"
    base = summaries[baseline]
    bk, bn = base["passed"], base["episodes"]
    lines = [
        "| Condition | Episodes | Success (95% CI) | Progress | Plan validity | "
        "Mean latency | vs baseline |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, s in enumerate(summaries):
        if i == baseline:
            verdict = "_baseline_"
        else:
            pv = two_proportion_p(s["passed"], s["episodes"], bk, bn)
            delta = (s["success_rate"] - base["success_rate"]) * 100
            star = "**significant**" if pv < 0.05 else "n.s."
            verdict = f"{delta:+.1f} pts, p={pv:.3f} ({star})"
        lines.append(
            f"| {s['condition']} | {s['episodes']} | {s['success_ci_text']} | "
            f"{s['mean_progress'] * 100:.0f}% | {s['plan_validity_rate'] * 100:.0f}% | "
            f"{s['mean_plan_latency_s']} s | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def run_sweep(
    cases: list[EvalCase],
    conditions: list[RunConfig],
    *,
    out_dir: Path = DEFAULT_RESULTS,
    run_id: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run several conditions over the same cases and write one comparison."""
    run_id = run_id or datetime.now(timezone.utc).strftime("sweep-%Y%m%d-%H%M%S")
    root = Path(out_dir) / run_id
    root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for i, cond in enumerate(conditions):
        if not quiet:
            print(f"\n=== condition {i + 1}/{len(conditions)}: {cond.label} ===", flush=True)
        s = run_eval(
            cases,
            seeds=cond.seeds,
            trials=cond.trials,
            llm=cond.llm,
            perception=cond.perception,
            ablation=cond.ablation,
            perturbation=cond.perturbation,
            allow_replan=cond.allow_replan,
            asr=cond.asr,
            constrain_vocab=cond.constrain_vocab,
            baseline=cond.baseline,
            out_dir=root,
            run_id=f"cond{i:02d}",
            quiet=quiet,
        )
        summaries.append(s)
    table = compare_runs(summaries)
    (root / "comparison.md").write_text(
        f"# Lang2Act condition comparison -- `{run_id}`\n\n{table}"
    )
    (root / "comparison.json").write_text(json.dumps({"conditions": summaries}, indent=2))
    print("\n" + table)
    print(f"Comparison written to {root / 'comparison.md'}")
    return {"run_dir": str(root), "conditions": summaries, "table": table}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m lang2act.eval",
        description="Run the frozen Lang2Act command set and write the results table.",
    )
    p.add_argument("--commands", type=Path, default=DEFAULT_COMMANDS, help="test-set YAML")
    p.add_argument("--seeds", type=int, default=3, help="seeds per command (default 3)")
    p.add_argument(
        "--trials", type=int, default=1,
        help="repeats per (command, seed); LLM sampling is stochastic, so >1 is a measurement",
    )
    p.add_argument("--llm", default=None, help="provider[:model], e.g. ollama:deepseek-r1")
    p.add_argument("--out", type=Path, default=DEFAULT_RESULTS, help="results directory")
    p.add_argument("--run-id", default=None, help="name the run folder")
    p.add_argument("--category", action="append", choices=CATEGORIES, help="only these categories")
    p.add_argument("--id", action="append", dest="ids", help="only these case ids")
    p.add_argument("--video", action="store_true", help="record an MP4 of the first seed")
    p.add_argument("--quiet", action="store_true", help="suppress the per-episode lines")
    p.add_argument(
        "--perception", default="oracle",
        help="oracle | vision | vision:owl -- where object poses come from",
    )
    p.add_argument(
        "--ablate", action="append", choices=AXES, default=None,
        help="cut an information channel; repeatable",
    )
    p.add_argument("--no-replan", action="store_true", help="disable the single re-plan")
    p.add_argument(
        "--perturb", default=None,
        help="axis=value, e.g. lighting=0.4 or depth_noise_m=0.01; repeatable with commas",
    )
    p.add_argument(
        "--sweep", default=None,
        help=f"run a named robustness sweep: {', '.join(ROBUSTNESS_SWEEPS)}",
    )
    p.add_argument(
        "--ablation-study", action="store_true",
        help="run the full system plus every single-axis ablation, and compare",
    )
    p.add_argument(
        "--compare-perception", action="store_true",
        help="run oracle and vision over the same cases and compare",
    )
    p.add_argument(
        "--asr", default="none",
        help="speech channel: none | wer=0.2[:content|function|mixed] | whisper[:size]",
    )
    p.add_argument(
        "--constrain-vocab", action="store_true",
        help="snap transcript tokens to the scene's object vocabulary (the mitigation)",
    )
    p.add_argument(
        "--baseline", default="lang2act", choices=BASELINES,
        help="which planner to run: lang2act | saycan | cap | openloop",
    )
    p.add_argument(
        "--baseline-study", action="store_true",
        help="run every baseline over the same cases and compare",
    )
    p.add_argument(
        "--voice-study", action="store_true",
        help="sweep the WER curve on the content and function channels, with and "
             "without vocabulary-constrained decoding",
    )
    return p


def parse_perturbation(spec: str | None) -> Perturbation:
    """``lighting=0.4,depth_noise_m=0.01`` -> a Perturbation."""
    if not spec:
        return Perturbation()
    fields_ = {f.name for f in __import__("dataclasses").fields(Perturbation)}
    kw: dict[str, Any] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition("=")
        key = key.strip()
        if key not in fields_:
            raise SystemExit(f"unknown perturbation axis {key!r}; choose from {sorted(fields_)}")
        kw[key] = int(val) if key in ("distractors", "seed") else float(val)
    return Perturbation(**kw)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_cases(args.commands)
    if args.category:
        cases = [c for c in cases if c.category in args.category]
    if args.ids:
        cases = [c for c in cases if c.id in args.ids]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    ablation = Ablation.from_names(args.ablate)
    if args.no_replan:
        ablation = Ablation.from_names(list(ablation.active) + ["no_replan"])
    base = RunConfig(
        llm=args.llm,
        perception=args.perception,
        ablation=ablation,
        perturbation=parse_perturbation(args.perturb),
        trials=args.trials,
        seeds=args.seeds,
        asr=args.asr,
        constrain_vocab=args.constrain_vocab,
        baseline=args.baseline,
    )

    conditions: list[RunConfig] | None = None
    if args.ablation_study:
        conditions = [RunConfig(**{**vars(base), "ablation": Ablation()})]
        for axis in AXES:
            conditions.append(
                RunConfig(**{**vars(base), "ablation": Ablation.from_names([axis])})
            )
    elif args.compare_perception:
        conditions = [
            RunConfig(**{**vars(base), "perception": "oracle"}),
            RunConfig(**{**vars(base), "perception": "vision"}),
        ]
    elif args.baseline_study:
        conditions = [
            RunConfig(**{**vars(base), "baseline": b}) for b in BASELINES
        ]
    elif args.voice_study:
        conditions = [RunConfig(**{**vars(base), "asr": "none"})]
        for ch in ("content", "function"):
            for w in WER_SWEEP[1:]:
                conditions.append(
                    RunConfig(**{**vars(base), "asr": f"wer={w}:{ch}"})
                )
        # The mitigation, on the channel it is meant to fix.
        for w in WER_SWEEP[1:]:
            conditions.append(
                RunConfig(
                    **{**vars(base), "asr": f"wer={w}:content", "constrain_vocab": True}
                )
            )
    elif args.sweep:
        if args.sweep not in ROBUSTNESS_SWEEPS:
            print(f"unknown sweep {args.sweep!r}; choose from {list(ROBUSTNESS_SWEEPS)}",
                  file=sys.stderr)
            return 2
        conditions = [
            RunConfig(**{**vars(base), "perception": "vision", "perturbation": pert})
            for pert in ROBUSTNESS_SWEEPS[args.sweep]
        ]

    if conditions:
        run_sweep(cases, conditions, out_dir=args.out, run_id=args.run_id, quiet=args.quiet)
        return 0

    summary = run_eval(
        cases,
        seeds=args.seeds,
        trials=args.trials,
        llm=args.llm,
        perception=args.perception,
        ablation=ablation,
        perturbation=base.perturbation,
        asr=args.asr,
        constrain_vocab=args.constrain_vocab,
        baseline=args.baseline,
        out_dir=args.out,
        run_id=args.run_id,
        video_first_seed=args.video,
        quiet=args.quiet,
    )
    print()
    print(Path(summary["run_dir"], "summary.md").read_text())
    print(f"Logs and table: {summary['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
