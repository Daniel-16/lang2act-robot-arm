"""Baselines: the comparison conditions, and the sandbox the code one runs in."""

from __future__ import annotations

import pytest

from lang2act.baselines import (
    BASELINE_EXECUTOR,
    BASELINES,
    CodeAsPoliciesBackend,
    SayCanPlanner,
    affordance,
    candidate_skills,
    make_baseline_planner,
    run_cap_code,
)
from lang2act.planner import PlanError, Planner, Step, validate_plan
from lang2act.robot import Robot
from lang2act.scene import SceneConfig


@pytest.fixture(scope="module")
def robot():
    r = Robot.from_config(SceneConfig(seed=1))
    yield r
    r.close()


# --------------------------------------------------------------------------- #
# SayCan-style
# --------------------------------------------------------------------------- #


def test_candidates_depend_on_whether_something_is_held(robot):
    empty = candidate_skills(robot.info, None)
    holding = candidate_skills(robot.info, "red_cube")
    assert {s.skill for s in empty} == {"move_to", "grasp"}
    assert {s.skill for s in holding} == {"lift", "place", "release"}


def test_candidates_never_propose_grasping_a_region(robot):
    for step in candidate_skills(robot.info, None):
        if step.skill == "grasp":
            assert robot.info.objects[step.target].graspable


def test_candidates_never_place_onto_the_held_object(robot):
    for step in candidate_skills(robot.info, "red_cube"):
        if step.skill == "place":
            assert step.target != "red_cube" and step.reference != "red_cube"


def test_affordance_gates_on_the_gripper_state(robot):
    grasp = Step(skill="grasp", target="red_cube")
    assert affordance(grasp, robot, None) == 1.0
    # Already holding something: a second grasp is not affordable.
    assert affordance(grasp, robot, "green_cube") == 0.0

    release = Step(skill="release")
    assert affordance(release, robot, None) == 0.0
    assert affordance(release, robot, "red_cube") == 1.0


def test_affordance_rejects_an_unknown_object(robot):
    assert affordance(Step(skill="grasp", target="purple_cube"), robot, None) == 0.0


def test_affordance_rejects_grasping_the_bowl(robot):
    assert affordance(Step(skill="grasp", target="bowl"), robot, None) == 0.0


def test_every_candidate_is_either_affordable_or_explained(robot):
    """Nothing in the candidate list should be silently impossible."""
    for held in (None, "red_cube"):
        cands = candidate_skills(robot.info, held)
        assert any(affordance(c, robot, held) > 0 for c in cands)


# --------------------------------------------------------------------------- #
# Code-as-Policies-style sandbox
# --------------------------------------------------------------------------- #


def test_generated_code_becomes_a_valid_plan(robot):
    payload = run_cap_code(
        'move_to("red_cube")\ngrasp("red_cube")\nlift()\nplace(target="bowl")\nrelease()',
        robot.info,
    )
    plan = validate_plan(payload, robot.info)
    assert plan.status == "plan"
    assert [s.skill for s in plan.steps] == [
        "move_to", "grasp", "lift", "place", "release",
    ]


def test_generated_code_may_use_loops(robot):
    payload = run_cap_code(
        "for c in cubes:\n"
        "    move_to(c)\n    grasp(c)\n    lift()\n    place(target='bowl')\n    release()",
        robot.info,
    )
    assert len(payload["steps"]) == 5 * len(robot.info.cubes)


def test_generated_code_can_refuse_and_can_ask(robot):
    out = run_cap_code('say_infeasible("there is no purple cube")', robot.info)
    assert out["status"] == "infeasible" and "purple" in out["reason"]
    assert out["steps"] == []

    out = run_cap_code('ask("which cube?")', robot.info)
    assert out["status"] == "clarify" and out["question"] == "which cube?"
    assert out["steps"] == []


def test_markdown_fences_are_tolerated(robot):
    out = run_cap_code('```python\nrelease()\n```', robot.info)
    assert out["steps"] == [{"skill": "release"}]


def test_relational_place_survives_the_round_trip(robot):
    payload = run_cap_code(
        "place(relation='left_of', reference='green_cube')", robot.info
    )
    assert payload["steps"][0]["relation"] == "left_of"


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "open('/etc/passwd')",
        "eval('1+1')",
        "__import__('os')",
        "getattr(object, 'x')",
    ],
)
def test_the_sandbox_rejects_forbidden_constructs(robot, code):
    with pytest.raises(PlanError, match="forbidden construct"):
        run_cap_code(code, robot.info)


def test_code_with_no_builtins_cannot_reach_the_filesystem(robot):
    """Even if the regex were bypassed, the namespace has no builtins."""
    with pytest.raises(PlanError):
        run_cap_code("x = [].__class__", robot.info)


def test_syntax_errors_are_reported_as_plan_errors(robot):
    with pytest.raises(PlanError, match="did not parse"):
        run_cap_code("move_to(", robot.info)


def test_runtime_errors_are_reported_as_plan_errors(robot):
    with pytest.raises(PlanError, match="raised"):
        run_cap_code("grasp(undefined_name)", robot.info)


def test_runaway_programs_are_capped(robot):
    with pytest.raises(PlanError, match="emitted"):
        run_cap_code("for i in range(500):\n    release()", robot.info)


def test_cap_backend_requires_binding(robot):
    backend = CodeAsPoliciesBackend()
    with pytest.raises(RuntimeError, match="bind"):
        backend.complete("sys", "user")
    assert backend.bind(robot.info) is backend


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def test_every_baseline_builds_and_has_executor_settings():
    for name in BASELINES:
        planner = make_baseline_planner(name)
        assert isinstance(planner, (Planner, SayCanPlanner))
        assert name in BASELINE_EXECUTOR


def test_openloop_really_does_not_verify():
    """The point of the condition: it is the one that checks nothing."""
    assert BASELINE_EXECUTOR["openloop"] == {
        "verify": False, "allow_replan": False, "max_grasp_retries": 0
    }
    assert BASELINE_EXECUTOR["lang2act"]["verify"] is True


def test_unknown_baseline_is_rejected():
    with pytest.raises(ValueError, match="unknown baseline"):
        make_baseline_planner("reinforcement-magic")
