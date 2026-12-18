"""Ablation axes: each must cut exactly the channel it claims and nothing else."""

from __future__ import annotations

import pytest

from lang2act.ablate import (
    AXES,
    Ablation,
    alias_map,
    deadlias_payload,
    transform_observation,
    visible_names,
)
from lang2act.describe import full_observation
from lang2act.robot import Robot
from lang2act.scene import SceneConfig


@pytest.fixture(scope="module")
def robot():
    r = Robot.from_config(SceneConfig(seed=1))
    yield r
    r.close()


@pytest.fixture(scope="module")
def observation(robot):
    return full_observation(robot)


def test_the_full_system_is_the_empty_ablation():
    abl = Ablation()
    assert not abl
    assert abl.active == ()
    assert abl.label == "full"


def test_label_names_every_active_axis():
    abl = Ablation.from_names(["no_scene", "no_replan"])
    assert bool(abl)
    assert abl.label == "no_scene+no_replan"


def test_unknown_axis_is_rejected():
    with pytest.raises(ValueError, match="unknown ablation axes"):
        Ablation.from_names(["no_such_thing"])


def test_every_declared_axis_can_be_constructed():
    for axis in AXES:
        assert Ablation.from_names([axis]).active == (axis,)


def test_no_spatial_facts_removes_the_block_and_keeps_the_objects(robot, observation):
    assert "Spatial facts:" in observation
    out, _ = transform_observation(observation, robot.info, Ablation(no_spatial_facts=True))
    assert "Spatial facts:" not in out
    assert "nearest first" not in out
    # The object list itself must survive -- this axis cuts derived relations,
    # not the scene.
    for name in robot.info.cubes:
        assert name in out
    assert "Gripper:" in out


def test_no_coordinates_removes_numeric_poses_but_keeps_qualitative_state(
    robot, observation
):
    out, _ = transform_observation(observation, robot.info, Ablation(no_coordinates=True))
    assert "x=+0" not in out and "x=-0" not in out
    assert "on the table" in out
    for name in robot.info.cubes:
        assert name in out


def test_no_scene_removes_everything(robot, observation):
    out, _ = transform_observation(observation, robot.info, Ablation(no_scene=True))
    for name in robot.info.cubes:
        assert name not in out
    assert "No scene information" in out


def test_shuffled_names_hides_the_colour_in_the_name(robot, observation):
    out, aliases = transform_observation(
        observation, robot.info, Ablation(shuffled_names=True)
    )
    assert aliases
    assert "red_cube" not in out
    assert "object_1" in out
    # The colour is still stated in prose; only the lexical shortcut from the
    # command's "red" straight to a name is removed.
    assert "red" in out


def test_alias_map_covers_every_object_and_is_deterministic(robot):
    a, b = alias_map(robot.info), alias_map(robot.info)
    assert a == b
    assert set(a.values()) == set(robot.info.names)


def test_visible_names_switches_between_real_and_alias(robot):
    assert visible_names(robot.info, {}) == list(robot.info.names)
    aliases = alias_map(robot.info)
    assert visible_names(robot.info, aliases) == list(aliases.keys())


def test_dealiasing_restores_real_names_anywhere_in_a_plan():
    aliases = {"object_1": "red_cube", "container_1": "bowl"}
    payload = {
        "status": "plan",
        "steps": [
            {"skill": "grasp", "target": "object_1"},
            {"skill": "place", "target": "container_1"},
            {"skill": "place", "relation": "left_of", "reference": "object_1"},
        ],
    }
    out = deadlias_payload(payload, aliases)
    assert out["steps"][0]["target"] == "red_cube"
    assert out["steps"][1]["target"] == "bowl"
    assert out["steps"][2]["reference"] == "red_cube"
    assert out["status"] == "plan"


def test_dealiasing_without_aliases_is_the_identity():
    payload = {"steps": [{"target": "red_cube"}]}
    assert deadlias_payload(payload, {}) is payload


def test_axes_compose(robot, observation):
    out, aliases = transform_observation(
        observation, robot.info, Ablation(no_spatial_facts=True, shuffled_names=True)
    )
    assert "Spatial facts:" not in out
    assert "object_1" in out and aliases
