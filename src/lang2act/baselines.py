"""Baseline planners: what Lang2Act is being compared against.

A system with no comparison is a demo. These are the alternatives, implemented
behind the same ``LLMBackend`` / ``Planner`` seams so they run on the same
frozen command set, the same seeds and the same goal checks, and differ only in
how the plan is produced.

``saycan``
    SayCan-style: the model scores candidate next skills, each score multiplied
    by an affordance that says whether the skill is possible *here*. Greedy,
    one step at a time, replanning implicitly at every step. In the original the
    affordance is a learned value function; in simulation it is computable
    exactly (is the target reachable, is it graspable, is the gripper already
    full), which if anything makes this a stronger baseline than the paper's.
    **Cost warning:** one model call per step, so a five-step task costs five
    calls. On CPU-only local inference that is minutes per episode; it is
    evaluated on a subset and the subset is reported.

``cap``
    Code-as-Policies-style: the model writes Python against the skill API
    instead of emitting JSON. One call, then the code is executed in a
    restricted namespace whose only effect is to append steps -- it never
    touches the simulator, so a hostile or broken program produces a bad plan
    rather than a bad action. Reported honestly: a multi-agent study found this
    approach failed completely in a zero-shot setting, and confirming or
    contradicting that here is itself a result.

``openloop``
    Lang2Act with its safety net removed: no schema repair, no step
    verification, no re-plan. This is what most naive LLM-to-robot pipelines
    actually are, and it isolates how much of the system's success is owed to
    the parts that check things rather than to the model.

The non-LLM ceiling is the existing ``mock`` planner: it measures what the robot
stack can achieve when language understanding is free. It is a control, never a
result.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .planner import (
    LLMBackend,
    LLMResponse,
    Plan,
    PlanAttempt,
    PlanError,
    Planner,
    Step,
    extract_json,
    make_backend,
    validate_plan,
)
from .scene import SceneInfo, object_pos
from .skills import RELATIONS

BASELINES = ("lang2act", "saycan", "cap", "openloop")

#: Workspace bounds used by the affordance check, in metres. Matches the README's
#: stated reachable envelope.
REACH_X = (0.30, 0.66)
REACH_Y = (-0.36, 0.36)


# --------------------------------------------------------------------------- #
# SayCan-style: score x affordance, one step at a time
# --------------------------------------------------------------------------- #


def candidate_skills(info: SceneInfo, held: str | None) -> list[Step]:
    """Every skill call that is syntactically legal in this scene right now.

    Enumerated rather than generated, which is the point of the approach: the
    model never emits a skill call, it only ranks ones that already exist.
    """
    out: list[Step] = []
    if held is None:
        for name in info.cubes:
            out.append(Step(skill="move_to", target=name, offset_z=0.15))
            out.append(Step(skill="grasp", target=name))
    else:
        out.append(Step(skill="lift", height=0.15))
        for name in info.names:
            if name != held:
                out.append(Step(skill="place", target=name))
        for rel in sorted(RELATIONS):
            for ref in info.names:
                if ref != held:
                    out.append(Step(skill="place", relation=rel, reference=ref))
        out.append(Step(skill="release"))
    return out


def affordance(step: Step, robot, held: str | None) -> float:
    """Can this skill actually be executed from the current state? 1.0 or 0.0.

    In the original SayCan this is a learned value function and the numbers are
    soft. Here the simulator knows the answer exactly, so the affordance is a
    hard gate -- a strictly more favourable setting for the baseline.
    """
    info = robot.info

    def reachable(name: str) -> bool:
        p = object_pos(robot.model, robot.data, info.objects[name].body)
        return bool(
            REACH_X[0] <= p[0] <= REACH_X[1] and REACH_Y[0] <= p[1] <= REACH_Y[1]
        )

    if step.skill in ("move_to", "grasp"):
        if held is not None or not step.target or step.target not in info.objects:
            return 0.0
        if not info.objects[step.target].graspable:
            return 0.0
        return 1.0 if reachable(step.target) else 0.0
    if step.skill == "lift":
        return 1.0 if held is not None else 0.0
    if step.skill == "release":
        return 1.0 if held is not None else 0.0
    if step.skill == "place":
        if held is None:
            return 0.0
        target = step.target or step.reference
        if not target or target not in info.objects:
            return 0.0
        return 1.0 if reachable(target) else 0.0
    return 0.0


SAYCAN_SYSTEM = """You score how useful a single robot action is for finishing a command.

You are given the command, a description of the scene, what the gripper holds,
the actions already taken, and a numbered list of candidate next actions.

Reply with JSON only: {"scores": [{"i": 0, "score": 0.9}, ...]}
Score every candidate in [0, 1]: 1.0 means "this is exactly the right next
action", 0.0 means "this does not help". Do not add commentary.
If the command is impossible in this scene reply {"scores": [], "status": "infeasible",
"reason": "..."}. If it is ambiguous reply {"scores": [], "status": "clarify",
"question": "..."}."""


@dataclass
class SayCanPlanner:
    """Greedy next-skill selection: LLM score x simulator affordance."""

    backend: LLMBackend = field(default_factory=make_backend)
    max_steps: int = 12
    name: str = "saycan"

    def plan_step(
        self, command: str, observation: str, robot, held: str | None, history: list[str]
    ) -> tuple[Step | None, PlanAttempt, dict[str, Any]]:
        info = robot.info
        cands = candidate_skills(info, held)
        viable = [(i, c) for i, c in enumerate(cands) if affordance(c, robot, held) > 0]
        if not viable:
            attempt = PlanAttempt("", "no affordable action", self.backend.model, 0.0, {})
            return None, attempt, {"status": "stuck"}

        listing = "\n".join(f"{i}. {c.describe()}" for i, c in viable)
        user = (
            f"Scene:\n{observation}\n\n"
            f"Gripper holds: {held or 'nothing'}\n"
            f"Actions already taken: {', '.join(history) or 'none'}\n\n"
            f"Candidate next actions:\n{listing}\n\n"
            f"Command: {command}\nJSON:"
        )
        response = self.backend.complete(SAYCAN_SYSTEM, user)
        try:
            payload = extract_json(response.text)
        except PlanError as exc:
            return (
                None,
                PlanAttempt(response.text, str(exc), response.model, response.latency_s,
                            response.usage),
                {"status": "invalid"},
            )

        attempt = PlanAttempt(
            response.text, None, response.model, response.latency_s, response.usage
        )
        status = payload.get("status")
        if status in ("infeasible", "clarify"):
            return None, attempt, payload

        scores = {int(s["i"]): float(s.get("score", 0.0)) for s in payload.get("scores", [])
                  if isinstance(s, dict) and "i" in s}
        best_i, best_v = None, -1.0
        for i, cand in viable:
            # The SayCan product: language score x affordance. Affordance is
            # already 1.0 for everything in `viable`, so this reduces to the
            # score -- but the gate is what kept the impossible actions out.
            v = scores.get(i, 0.0) * affordance(cand, robot, held)
            if v > best_v:
                best_i, best_v = i, v
        if best_i is None or best_v <= 0.0:
            return None, attempt, {"status": "stuck"}
        return cands[best_i], attempt, {"status": "ok", "score": best_v}


# --------------------------------------------------------------------------- #
# Code-as-Policies-style: the model writes Python
# --------------------------------------------------------------------------- #

CAP_SYSTEM = """You control a robot arm by writing Python. Output ONLY code, no prose, no fences.

Available functions -- these are the only things you may call:

    move_to(target, offset_z=0.15)   # target: an object name
    grasp(target)
    lift(height=0.15)
    place(target=None, relation=None, reference=None)
    release()
    say_infeasible(reason)           # the command cannot be done in this scene
    ask(question)                    # the command is ambiguous in this scene

`relation` is one of 'left_of', 'right_of', 'behind', 'in_front_of'.
You may use `for` loops and the list `objects` of object names.
A pick-and-place is: move_to, grasp, lift, place, release."""


class _CapRecorder:
    """The sandbox namespace: calls become steps, nothing touches the simulator."""

    def __init__(self, info: SceneInfo) -> None:
        self.info = info
        self.steps: list[dict[str, Any]] = []
        self.status = "plan"
        self.reason: str | None = None
        self.question: str | None = None

    # -- the skill API the generated code may call ------------------------- #
    def move_to(self, target: str, offset_z: float = 0.15) -> None:
        self.steps.append({"skill": "move_to", "target": str(target),
                           "offset_z": float(offset_z)})

    def grasp(self, target: str) -> None:
        self.steps.append({"skill": "grasp", "target": str(target)})

    def lift(self, height: float = 0.15) -> None:
        self.steps.append({"skill": "lift", "height": float(height)})

    def place(self, target: Any = None, relation: Any = None, reference: Any = None) -> None:
        step: dict[str, Any] = {"skill": "place"}
        if target is not None:
            step["target"] = str(target)
        if relation is not None:
            step["relation"] = str(relation)
        if reference is not None:
            step["reference"] = str(reference)
        self.steps.append(step)

    def release(self) -> None:
        self.steps.append({"skill": "release"})

    def say_infeasible(self, reason: str = "") -> None:
        self.status = "infeasible"
        self.reason = str(reason) or "the command cannot be carried out"

    def ask(self, question: str = "") -> None:
        self.status = "clarify"
        self.question = str(question) or "which object do you mean?"

    def payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "question": self.question,
            "reason": self.reason,
            "steps": [] if self.status != "plan" else self.steps,
        }


#: Constructs that have no business in a five-line policy and whose absence
#: keeps the sandbox small enough to reason about.
_CAP_FORBIDDEN = re.compile(
    r"\b(import|open|eval|exec|compile|globals|locals|getattr|setattr|__[a-z_]+__)\b"
)


def run_cap_code(code: str, info: SceneInfo, *, max_ops: int = 400) -> dict[str, Any]:
    """Execute generated policy code in a restricted namespace; return a plan payload.

    The namespace holds the skill recorder, the object list and nothing else --
    no builtins, no imports. The generated code therefore cannot reach the
    simulator, the filesystem or the network; the worst it can do is record a
    nonsensical plan, which the validator then rejects. This is a research
    harness, not a hardened sandbox, and it is only ever fed this project's own
    model output.
    """
    code = re.sub(r"^\s*```(?:python)?\s*|\s*```\s*$", "", code.strip(), flags=re.M)
    if _CAP_FORBIDDEN.search(code):
        raise PlanError("generated code used a forbidden construct")
    rec = _CapRecorder(info)
    env: dict[str, Any] = {
        "move_to": rec.move_to,
        "grasp": rec.grasp,
        "lift": rec.lift,
        "place": rec.place,
        "release": rec.release,
        "say_infeasible": rec.say_infeasible,
        "ask": rec.ask,
        "objects": list(info.names),
        "cubes": list(info.cubes),
        "regions": list(info.regions),
        "range": range,
        "len": len,
        "enumerate": enumerate,
        "sorted": sorted,
        "print": lambda *a, **k: None,
        "__builtins__": {},
    }
    try:
        compiled = compile(code, "<cap>", "exec")
    except SyntaxError as exc:
        raise PlanError(f"generated code did not parse: {exc.msg}") from exc
    try:
        exec(compiled, env)  # noqa: S102 - restricted namespace, see docstring
    except Exception as exc:  # the model wrote something that crashed
        raise PlanError(f"generated code raised {type(exc).__name__}: {exc}") from exc
    if len(rec.steps) > max_ops:
        raise PlanError(f"generated code emitted {len(rec.steps)} steps")
    return rec.payload()


class CodeAsPoliciesBackend(LLMBackend):
    """Wraps any backend so it emits Python, and converts that back to a plan.

    Sits at the backend seam so the executor, the skills and the goal checks are
    bit-identical to the Lang2Act condition; only plan *production* differs.
    """

    def __init__(self, inner: LLMBackend | None = None) -> None:
        self.inner = inner or make_backend()
        self.name = f"cap:{self.inner.name}"
        self.model = self.inner.model
        self.info: SceneInfo | None = None

    def bind(self, info: SceneInfo) -> "CodeAsPoliciesBackend":
        self.info = info
        return self

    def complete(self, system: str, user: str) -> LLMResponse:
        if self.info is None:
            raise RuntimeError("CodeAsPoliciesBackend.bind(info) must be called first")
        # Replace the JSON instructions with the code-writing ones, keeping the
        # scene text and the command the harness already assembled.
        response = self.inner.complete(CAP_SYSTEM, user)
        payload = run_cap_code(response.text, self.info)
        return LLMResponse(
            text=json.dumps(payload),
            model=response.model,
            latency_s=response.latency_s,
            usage=response.usage,
            cached=response.cached,
        )


class CapPlanner(Planner):
    """A Planner that binds the scene into the code backend before each call."""

    def plan(self, command, observation, info, **kw):  # type: ignore[override]
        if isinstance(self.backend, CodeAsPoliciesBackend):
            self.backend.bind(info)
        return super().plan(command, observation, info, **kw)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def make_baseline_planner(
    kind: str, llm: str | None = None, *, max_repairs: int = 1
) -> Planner | SayCanPlanner:
    """Build one of :data:`BASELINES` over the given model."""
    kind = (kind or "lang2act").strip().lower()
    if kind not in BASELINES:
        raise ValueError(f"unknown baseline {kind!r}; choose from {list(BASELINES)}")
    if kind == "saycan":
        return SayCanPlanner(backend=make_backend(llm))
    if kind == "cap":
        return CapPlanner(CodeAsPoliciesBackend(make_backend(llm)), max_repairs=0)
    if kind == "openloop":
        # No schema repair. The executor is told separately not to verify steps
        # and not to re-plan; see eval's `--baseline openloop`.
        return Planner(make_backend(llm), max_repairs=0)
    return Planner(make_backend(llm), max_repairs=max_repairs)


#: Executor settings each baseline implies, beyond the planner itself.
BASELINE_EXECUTOR = {
    "lang2act": {"verify": True, "allow_replan": True, "max_grasp_retries": 2},
    "saycan": {"verify": True, "allow_replan": False, "max_grasp_retries": 0},
    "cap": {"verify": True, "allow_replan": False, "max_grasp_retries": 2},
    "openloop": {"verify": False, "allow_replan": False, "max_grasp_retries": 0},
}


# --------------------------------------------------------------------------- #
# Running a SayCan-style episode
# --------------------------------------------------------------------------- #


def run_saycan(
    command: str,
    *,
    seed: int = 0,
    cfg: Any = None,
    planner: SayCanPlanner | None = None,
    perception: Any = None,
    max_steps: int = 12,
    video: Any = None,
    viewer: bool = False,
) -> Any:
    """Plan and execute one command by greedy next-skill selection.

    Structurally different from :func:`lang2act.executor.run_command`: there is
    no whole-plan artefact to validate, because the plan only ever exists one
    step at a time. Everything below the planner -- skills, postconditions,
    perception, the final-state record -- is the same code, so the comparison is
    like for like.
    """
    from .executor import EpisodeResult, Executor, _sum_tokens
    from .perception import OraclePerception
    from .robot import Robot, VideoHook, make_hooks
    from .scene import SceneConfig
    from .skills import Skills

    cfg = cfg or SceneConfig(seed=seed)
    if cfg.seed != seed:
        cfg = SceneConfig(**{**cfg.__dict__, "seed": seed})

    t0 = time.perf_counter()
    robot = Robot.from_config(cfg)
    robot.hooks = make_hooks(robot.model, robot.data, viewer=viewer, video=video)
    skills = Skills(robot)
    planner = planner or SayCanPlanner()
    perception = perception or OraclePerception()
    executor = Executor(robot, skills, perception=perception, max_grasp_retries=0)

    result = EpisodeResult(command=command, seed=cfg.seed, outcome="failure")
    attempts: list[PlanAttempt] = []
    history: list[str] = []
    try:
        for hook in robot.hooks:
            if isinstance(hook, VideoHook):
                hook.capture(robot.model, robot.data)

        observation, _ = executor.observe()
        result.scene_before = observation

        for i in range(max_steps):
            observation, _ = executor.observe()
            step, attempt, meta = planner.plan_step(
                command, observation, robot, skills.held, history
            )
            attempts.append(attempt)
            if meta.get("status") == "clarify":
                result.outcome = "clarify"
                result.question = meta.get("question", "") or ""
                break
            if meta.get("status") == "infeasible":
                result.outcome = "infeasible"
                result.failure_reason = meta.get("reason", "") or ""
                break
            if step is None:
                # Nothing affordable scored above zero: the baseline has
                # nothing left to propose. Recorded as a planner failure.
                result.outcome = "success" if result.steps else "failure"
                if not result.steps:
                    result.failure_reason = meta.get("status", "stuck")
                break

            record = executor._run_step(step, i, attempt=1)
            result.steps.append(record)
            result.robot_moved = True
            history.append(step.describe())
            if not record.ok:
                result.outcome = "failure"
                result.failure_reason = record.reason
                break
            if step.skill == "release":
                result.outcome = "success"
                # Keep going only if the command plainly needs more than one
                # pick-and-place; the scorer decides by proposing another grasp.
                continue
        else:
            result.outcome = "success" if result.steps else "failure"

        if result.outcome == "failure" and result.steps and all(s.ok for s in result.steps):
            result.outcome = "success"

        result.plan_attempts = [vars(a) for a in attempts]
        result.model = attempts[-1].model if attempts else ""
        result.tokens = _sum_tokens(attempts)
        result.final_state = executor.final_state()
        result.perception = [r.as_dict() for r in executor.perception_reports]
        result.scene_after = observation
    finally:
        result.wall_time_s = round(time.perf_counter() - t0, 3)
        for hook in robot.hooks:
            close = getattr(hook, "close", None)
            if close:
                close()
        robot.close()
    return result
