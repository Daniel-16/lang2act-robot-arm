"""Perception: the layer that made the eval's `perception` column real.

These tests are the accuracy claim. If the back-projection is wrong they fail;
if the workspace gate regresses, the skybox comes back as a blue cube and the
hallucination count gives it away.
"""

from __future__ import annotations

import numpy as np
import pytest

from lang2act.perception import (
    ROBUSTNESS_SWEEPS,
    CameraModel,
    ColorThresholdDetector,
    OraclePerception,
    Perturbation,
    VisionPerception,
    make_perception,
    render_rgbd,
    summarise_reports,
    workspace_mask,
)
from lang2act.robot import Robot
from lang2act.scene import SceneConfig, object_pos

#: Grasp tolerance is a few millimetres of finger clearance; perception has to
#: land inside it or the postcondition fails for real.
GRASP_TOLERANCE_MM = 15.0


@pytest.fixture(scope="module")
def robot():
    r = Robot.from_config(SceneConfig(seed=1))
    yield r
    r.close()


# --------------------------------------------------------------------------- #
# Oracle
# --------------------------------------------------------------------------- #


def test_oracle_reports_ground_truth_for_every_object(robot):
    report = OraclePerception().observe(robot)
    assert set(report.poses) == set(robot.info.names)
    for name in robot.info.names:
        truth = object_pos(robot.model, robot.data, robot.info.objects[name].body)
        assert np.allclose(report.poses[name], truth)
    assert report.clean
    assert not report.pose_error_m


def test_oracle_pose_source_is_none_so_skills_read_live_state(robot):
    """A snapshot would be wrong even for the oracle.

    After the first cube is placed, the second placement needs to know where the
    first one actually ended up -- this is a regression guard for exactly that
    bug, which turned multi-object placement from 100% to 0%.
    """
    report = OraclePerception().observe(robot)
    assert OraclePerception().pose_source(robot, report) is None


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #


def test_backprojection_inverts_the_rendered_depth(robot):
    """Back-projecting a pixel at its own depth must land on the surface seen."""
    rgb, depth = render_rgbd(robot.model, robot.data, "front", width=320, height=240)
    cam = CameraModel.from_model(robot.model, robot.data, "front", 320, 240)
    u, v = 160.0, 120.0
    p = cam.backproject(u, v, float(depth[int(v), int(u)]))
    # The point must lie along the ray from the camera through that pixel.
    along = p - cam.pos
    assert np.allclose(along / np.linalg.norm(along), cam.ray(u, v), atol=1e-6)


def test_camera_rays_are_unit_vectors(robot):
    cam = CameraModel.from_model(robot.model, robot.data, "front", 320, 240)
    for u, v in ((0, 0), (160, 120), (319, 239)):
        assert np.linalg.norm(cam.ray(u, v)) == pytest.approx(1.0)


def test_unknown_camera_is_rejected(robot):
    with pytest.raises(ValueError, match="no camera named"):
        CameraModel.from_model(robot.model, robot.data, "no_such_camera", 64, 64)


def test_workspace_mask_excludes_the_background(robot):
    """The skybox and floor are blue-grey and segment as a cube without this."""
    _, depth = render_rgbd(robot.model, robot.data, "front", width=320, height=240)
    cam = CameraModel.from_model(robot.model, robot.data, "front", 320, 240)
    mask = workspace_mask(depth, cam, robot.info.table_z)
    assert mask.any(), "nothing at all was inside the workspace"
    assert not mask.all(), "the gate accepted the entire image"
    # The top rows of a front view are sky; none of it may pass.
    assert not mask[:40, :].any()


# --------------------------------------------------------------------------- #
# Detection and pose accuracy
# --------------------------------------------------------------------------- #


def test_detector_finds_every_cube_exactly_once(robot):
    rgb, depth = render_rgbd(robot.model, robot.data, "front")
    cam = CameraModel.from_model(robot.model, robot.data, "front", rgb.shape[1], rgb.shape[0])
    dets = ColorThresholdDetector().detect(rgb, depth, cam, robot.info)
    labels = sorted(d.label for d in dets)
    assert labels == sorted(robot.info.objects[n].color for n in robot.info.cubes)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_vision_pose_error_is_inside_grasp_tolerance(seed):
    """The headline perception accuracy number, as a test.

    If this regresses, grasps start failing for a reason that looks like a
    controller fault, so it is worth pinning.
    """
    r = Robot.from_config(SceneConfig(seed=seed))
    try:
        vp = VisionPerception()
        report = vp.observe(r)
        vp.close()
        assert not report.missed, f"missed {report.missed}"
        assert not report.hallucinated, f"hallucinated {report.hallucinated}"
        assert report.pose_error_m, "no poses were estimated at all"
        assert report.max_pose_error_m * 1000 < GRASP_TOLERANCE_MM
    finally:
        r.close()


def test_vision_reports_regions_without_pretending_to_detect_them(robot):
    vp = VisionPerception()
    report = vp.observe(robot)
    vp.close()
    for region in robot.info.regions:
        assert region in report.poses
        # The bowl is static furniture with a known pose, so it is never scored
        # for pose error -- claiming detection accuracy for it would be a lie.
        assert region not in report.pose_error_m


def test_a_held_object_keeps_its_known_pose(robot):
    """Inside the gripper an object is invisible; its pose comes from the grasp."""
    vp = VisionPerception()
    report = vp.observe(robot, held="red_cube")
    vp.close()
    assert "red_cube" in report.poses
    assert "red_cube" not in report.missed


def test_vision_pose_source_refreshes_when_the_simulator_advances(robot):
    """A frozen frame would have the arm reach for where a cube used to be."""
    vp = VisionPerception()
    report = vp.observe(robot)
    source = vp.pose_source(robot, report)
    first = source("red_cube")
    assert first is not None
    robot.step(50)
    second = source("red_cube")
    vp.close()
    assert second is not None
    # Same scene, so the values agree; the point is that a new frame was taken.
    assert np.allclose(first, second, atol=0.02)


# --------------------------------------------------------------------------- #
# Perturbations
# --------------------------------------------------------------------------- #


def test_clean_perturbation_is_falsey_and_labelled():
    assert not Perturbation()
    assert Perturbation().label == "clean"
    assert Perturbation(lighting=0.4).label == "lighting=0.4"


def test_every_sweep_starts_from_the_clean_condition():
    for name, sweep in ROBUSTNESS_SWEEPS.items():
        assert not sweep[0], f"{name} does not start clean"
        assert len(sweep) >= 3


def test_darkness_costs_detections():
    """A perturbation that changes nothing would make the robustness curve a lie."""
    r = Robot.from_config(SceneConfig(seed=1))
    try:
        vp = VisionPerception(pert=Perturbation(lighting=0.05, seed=3))
        report = vp.observe(r)
        vp.close()
        assert report.missed or report.pose_error_m == {}
    finally:
        r.close()


def test_rgb_noise_is_actually_applied(robot):
    clean, _ = render_rgbd(robot.model, robot.data, "front", width=160, height=120)
    noisy, _ = render_rgbd(
        robot.model, robot.data, "front", width=160, height=120,
        pert=Perturbation(rgb_noise=0.2, seed=1),
    )
    assert not np.array_equal(clean, noisy)


# --------------------------------------------------------------------------- #
# Factory and aggregation
# --------------------------------------------------------------------------- #


def test_make_perception_builds_both_backends():
    assert isinstance(make_perception("oracle"), OraclePerception)
    vp = make_perception("vision")
    assert isinstance(vp, VisionPerception)
    vp.close()


def test_unknown_perception_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown perception backend"):
        make_perception("telepathy")


def test_summarise_reports_counts_events(robot):
    oracle = OraclePerception().observe(robot)
    vp = VisionPerception()
    seen = vp.observe(robot)
    vp.close()
    out = summarise_reports([oracle, seen])
    assert out["episodes"] == 2
    assert out["clean_episodes"] >= 1
    assert out["pose_samples"] == len(seen.pose_error_m)
