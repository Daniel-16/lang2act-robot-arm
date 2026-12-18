"""Simulator state -> text, for the planner's prompt.

This is the perception layer stand-in for v1: object poses come from the
simulator rather than from a camera. Keeping it behind one function means
swapping in real vision later is a change to this module only -- and it means
the eval can attribute a failure to *perception* (the description was wrong)
separately from *planning* and *control*.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .robot import Robot
from .scene import SceneInfo, is_inside_region, object_pos

#: A pose lookup: name -> (3,) position, or None to fall back to ground truth.
PoseSource = Callable[[str], "np.ndarray | None"] | None


def _pos_of(robot: Robot, name: str, poses: PoseSource = None) -> np.ndarray:
    """The position to *describe*: perceived when perception is active.

    The planner must be told what the robot believes, not what is true --
    otherwise a perception error could never cause a planning mistake, and the
    eval's perception column would stay empty for a second reason.
    """
    if poses is not None:
        believed = poses(name)
        if believed is not None:
            return np.asarray(believed, dtype=float)
    return object_pos(robot.model, robot.data, robot.info.objects[name].body)

FRAME_NOTE = (
    "Coordinates are in metres on the table surface (z = 0 is the table top). "
    "The robot base is at x=0, y=0. +x points away from the base, "
    "+y is to the robot's left, +z is up."
)


def object_state(
    robot: Robot, name: str, *, held: str | None = None, poses: PoseSource = None
) -> str:
    """One of ``held``, ``in the bowl``, ``on the table``."""
    info = robot.info
    if held == name:
        return "held by the gripper"
    for region in info.regions:
        if is_inside_region(robot.model, robot.data, info, name, region):
            return f"inside the {region}"
    z = float(_pos_of(robot, name, poses)[2])
    if z > info.table_z + info.objects[name].rest_z + 0.02:
        return "in the air"
    return "on the table"


def describe_scene(
    robot: Robot,
    *,
    held: str | None = None,
    include_frame: bool = True,
    poses: PoseSource = None,
    missing: list[str] | None = None,
) -> str:
    """A compact, deterministic English description of the current scene."""
    info: SceneInfo = robot.info
    lines: list[str] = []
    if include_frame:
        lines.append(FRAME_NOTE)
    lines.append("Objects:")

    unseen = set(missing or [])
    for name in info.cubes:
        if name in unseen:
            # Not detected this frame. Saying nothing would be a quiet lie; the
            # planner is told the scene is incomplete so it can ask.
            continue
        o = info.objects[name]
        p = _pos_of(robot, name, poses)
        lines.append(
            f"- {name}: a {o.color} cube {o.radius * 200:.0f} cm on a side, "
            f"at x={p[0]:+.3f}, y={p[1]:+.3f}, z={p[2]:+.3f}, "
            f"{object_state(robot, name, held=held, poses=poses)}"
        )
    for name in info.regions:
        o = info.objects[name]
        p = _pos_of(robot, name, poses)
        contents = [
            c for c in info.cubes if is_inside_region(robot.model, robot.data, info, c, name)
        ]
        lines.append(
            f"- {name}: a {o.color} {o.kind}, inner radius {o.radius * 100:.0f} cm, "
            f"rim {o.rim_z * 100:.0f} cm high, at x={p[0]:+.3f}, y={p[1]:+.3f}. "
            f"Contains: {', '.join(contents) if contents else 'nothing'}"
        )

    if unseen:
        lines.append(
            f"Note: {len(unseen)} object(s) expected in this scene were not "
            "detected and are not listed above."
        )

    tcp = robot.tcp_pos
    holding = held if held is not None else "nothing"
    lines.append(
        f"Gripper: holding {holding}, jaw opening {robot.gripper_width * 100:.1f} cm, "
        f"tool centre point at x={tcp[0]:+.3f}, y={tcp[1]:+.3f}, z={tcp[2]:+.3f}."
    )
    return "\n".join(lines)


def describe_objects(info: SceneInfo) -> str:
    """One line listing the legal object names, for the prompt's enum."""
    return ", ".join(info.names)


def pairwise_relations(robot: Robot, *, poses: PoseSource = None,
                       missing: list[str] | None = None) -> str:
    """Relational facts a planner would otherwise have to derive from coordinates.

    Supplying these explicitly is what lifts the "relational" eval category from
    coin-flip to reliable: LLMs are poor at comparing signed floats, and the
    comparison is cheap and exact to do here.
    """
    info = robot.info
    unseen = set(missing or [])
    cubes = [c for c in info.cubes if c not in unseen]
    if not cubes:
        return ""
    pos = {n: _pos_of(robot, n, poses) for n in info.names if n not in unseen}
    lines = ["Spatial facts:"]

    for region in info.regions:
        ranked = sorted(cubes, key=lambda c: float(np.linalg.norm(pos[c][:2] - pos[region][:2])))
        dists = ", ".join(
            f"{c} {np.linalg.norm(pos[c][:2] - pos[region][:2]):.3f} m" for c in ranked
        )
        lines.append(f"- distance to {region}, nearest first: {dists}")

    left_to_right = sorted(cubes, key=lambda c: -float(pos[c][1]))
    lines.append(
        "- from the robot's left to its right (decreasing y): " + ", ".join(left_to_right)
    )
    far_to_near = sorted(cubes, key=lambda c: -float(pos[c][0]))
    lines.append("- from farthest to nearest the base (decreasing x): " + ", ".join(far_to_near))
    return "\n".join(lines)


def full_observation(
    robot: Robot,
    *,
    held: str | None = None,
    poses: PoseSource = None,
    missing: list[str] | None = None,
) -> str:
    """The exact text handed to the planner.

    ``poses`` and ``missing`` come from a :class:`~lang2act.perception.
    PerceptionReport` when vision is active; both default to the v1 behaviour of
    reading the simulator directly.
    """
    parts = [
        describe_scene(robot, held=held, poses=poses, missing=missing),
        pairwise_relations(robot, poses=poses, missing=missing),
    ]
    return "\n".join(p for p in parts if p)
