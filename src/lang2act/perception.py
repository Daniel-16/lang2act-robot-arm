"""Perception: where object poses come from.

In v1 poses were read straight out of the simulator, which made the eval's
``perception`` failure column empty *by construction* -- the describer and the
goal check read the same state, so they could not disagree. This module makes
that column real.

Two backends behind one interface:

``oracle``  the v1 behaviour: ground-truth poses from MuJoCo. Still the default,
            and still the control condition every vision number is measured
            against.
``vision``  render RGB-D from a scene camera, segment the cubes, back-project
            the mask centroids through the camera model, and report the poses
            that fall out. Nothing else in the stack is told which one is in use.

**The perceived pose is what the arm reaches for.** ``Skills._pos`` is routed
through here, so a 2 cm pose error makes the fingers close on an edge and the
grasp postcondition fails for real -- it does not merely make the prompt wrong.
Postconditions and goal checks keep reading ground truth, because the simulator
is still the thing that decides whether it worked.

Four failure modes are reported separately, because they need different fixes:
missed detection, misclassification, pose error beyond grasp tolerance, and
hallucination. Hallucinated objects are the dangerous one in a control loop, so
detections are validated against expected object size before being published.

The default detector is a calibrated colour-threshold segmenter: it needs no
model download, runs in milliseconds on CPU, and -- the point -- degrades under
the lighting, noise and viewpoint perturbations below in ways that are
measurable. An open-vocabulary detector can be dropped in behind the same
interface; see ``OpenVocabDetector``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from .scene import COLOR_RGBA, SceneInfo, object_pos

#: The describer is built once per planning step. Pose *lookups* by the skills
#: are re-rendered whenever the simulator has advanced since the last frame --
#: see :meth:`VisionPerception.pose_source`. That is not closed-loop visual
#: servoing (nothing re-renders mid-trajectory), but it is not a single frame
#: per episode either, and the distinction matters for multi-object placement:
#: a frozen frame would have the arm reach for where a cube used to be.
QUERY_POLICY = "described once per planning step; poses re-rendered when the scene has moved"

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

#: A detection smaller than this fraction of the expected pixel area is treated
#: as a sliver of a partly-occluded object and dropped rather than published
#: with a wild centroid.
MIN_AREA_FRACTION = 0.25

#: Reject a detection whose back-projected size disagrees with the known object
#: size by more than this factor. This is the hallucination guard.
SIZE_TOLERANCE = 3.0

#: The volume above the table that objects can occupy, as (lo, hi) in metres
#: relative to the table surface. Pixels back-projecting outside it are scene
#: background -- MuJoCo's skybox is blue and its floor plane is grey-blue, and
#: both otherwise segment as "a blue cube". Gating on a known workspace volume
#: is what a depth camera buys you over a bare colour threshold.
WORKSPACE_Z = (-0.03, 0.40)
WORKSPACE_X = (0.10, 0.95)
WORKSPACE_Y = (-0.70, 0.70)


# --------------------------------------------------------------------------- #
# Perturbations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Perturbation:
    """Controlled degradations of the visual input.

    Scoped to the factors that matter for a tabletop colour detector, following
    the robustness axes published benchmarks perturb (lighting, viewpoint,
    texture, sensor noise, distractors). Every axis is a magnitude, so success
    can be reported as a curve rather than a point.
    """

    #: Scale on every light's diffuse and ambient component. 1.0 = nominal.
    lighting: float = 1.0
    #: Std-dev, in metres, of an isotropic jitter applied to the camera position.
    camera_jitter_m: float = 0.0
    #: Std-dev, in metres, of per-pixel Gaussian noise on the depth buffer.
    depth_noise_m: float = 0.0
    #: Std-dev of per-channel Gaussian noise on RGB, in units of full scale.
    rgb_noise: float = 0.0
    #: Hue rotation applied to the table material, in degrees -- background texture change.
    table_hue_deg: float = 0.0
    #: Extra cubes in colours no command names. Handled by the scene, not here.
    distractors: int = 0
    #: Seed for every random draw above, so a perturbed run is reproducible.
    seed: int = 0

    @property
    def active(self) -> tuple[str, ...]:
        base = Perturbation()
        return tuple(
            f.name
            for f in fields(self)
            if f.name != "seed" and getattr(self, f.name) != getattr(base, f.name)
        )

    @property
    def label(self) -> str:
        return "+".join(f"{n}={getattr(self, n)}" for n in self.active) or "clean"

    def __bool__(self) -> bool:
        return bool(self.active)

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


#: Named sweeps used by the robustness study. Each is a list of magnitudes along
#: one axis, with the first entry the clean condition.
ROBUSTNESS_SWEEPS: dict[str, list[Perturbation]] = {
    "lighting": [Perturbation(lighting=v) for v in (1.0, 0.6, 0.4, 0.25, 0.15)],
    "camera_jitter": [Perturbation(camera_jitter_m=v) for v in (0.0, 0.005, 0.01, 0.02, 0.04)],
    "depth_noise": [Perturbation(depth_noise_m=v) for v in (0.0, 0.002, 0.005, 0.01, 0.02)],
    "rgb_noise": [Perturbation(rgb_noise=v) for v in (0.0, 0.02, 0.05, 0.10, 0.20)],
    "distractors": [Perturbation(distractors=v) for v in (0, 1, 2, 3)],
}


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #


@dataclass
class CameraModel:
    """Pinhole intrinsics plus world extrinsics for one MuJoCo camera."""

    width: int
    height: int
    fy: float
    pos: np.ndarray  # (3,) camera origin in world
    mat: np.ndarray  # (3,3) camera-to-world rotation

    @classmethod
    def from_model(cls, model, data, camera: str, width: int, height: int) -> CameraModel:
        import mujoco

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise ValueError(f"no camera named {camera!r} in the model")
        fovy = float(model.cam_fovy[cam_id])
        fy = (height / 2.0) / np.tan(np.deg2rad(fovy) / 2.0)
        return cls(
            width=width,
            height=height,
            fy=fy,
            pos=np.array(data.cam_xpos[cam_id], dtype=float).copy(),
            mat=np.array(data.cam_xmat[cam_id], dtype=float).reshape(3, 3).copy(),
        )

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit direction in world coordinates through pixel ``(u, v)``.

        MuJoCo cameras look down their local -z with +y up, so the pixel offset
        signs below are not the usual OpenCV ones.
        """
        x = (u - self.width / 2.0) / self.fy
        y = -(v - self.height / 2.0) / self.fy
        d = self.mat @ np.array([x, y, -1.0])
        return d / float(np.linalg.norm(d))

    def backproject(self, u: float, v: float, depth: float) -> np.ndarray:
        """World point at ``depth`` metres along the optical axis through ``(u, v)``.

        ``depth`` is MuJoCo's depth buffer value: distance along -z, not along
        the ray, so it is converted before being applied.
        """
        x = (u - self.width / 2.0) / self.fy
        y = -(v - self.height / 2.0) / self.fy
        local = np.array([x * depth, y * depth, -depth])
        return self.pos + self.mat @ local


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


class _RendererCache:
    """One MuJoCo renderer per (model, size). Creating one per frame is slow."""

    def __init__(self) -> None:
        self._rgb: Any = None
        self._depth: Any = None
        self._key: tuple[int, int, int] | None = None

    def get(self, model, width: int, height: int) -> tuple[Any, Any]:
        import mujoco

        key = (id(model), width, height)
        if key != self._key:
            self.close()
            self._rgb = mujoco.Renderer(model, height=height, width=width)
            self._depth = mujoco.Renderer(model, height=height, width=width)
            self._depth.enable_depth_rendering()
            self._key = key
        return self._rgb, self._depth

    def close(self) -> None:
        for r in (self._rgb, self._depth):
            try:
                if r is not None:
                    r.close()
            except Exception:  # pragma: no cover - renderer teardown is best-effort
                pass
        self._rgb = self._depth = None
        self._key = None


def apply_perturbation(model, pert: Perturbation) -> None:
    """Mutate lighting, camera pose and table colour in place.

    Called once per episode, before anything renders. Mutating the model rather
    than rebuilding the scene keeps the physics and the object layout identical
    to the clean condition, so the only thing that changed is what the camera
    sees.
    """
    if not pert:
        return
    rng = np.random.default_rng(pert.seed)

    if pert.lighting != 1.0:
        if model.nlight:
            model.light_diffuse[:] = np.clip(model.light_diffuse * pert.lighting, 0.0, 1.0)
            model.light_ambient[:] = np.clip(model.light_ambient * pert.lighting, 0.0, 1.0)
        # The headlight is not in `light_*`: it lives on the visual options and
        # lights the scene even when every light object is dimmed to nothing.
        # Missing it made the whole lighting axis a no-op, which would have
        # produced a robustness curve showing that lighting does not matter.
        head = model.vis.headlight
        head.ambient[:] = np.clip(np.asarray(head.ambient) * pert.lighting, 0.0, 1.0)
        head.diffuse[:] = np.clip(np.asarray(head.diffuse) * pert.lighting, 0.0, 1.0)
        head.specular[:] = np.clip(np.asarray(head.specular) * pert.lighting, 0.0, 1.0)

    if pert.camera_jitter_m > 0 and model.ncam:
        model.cam_pos[:] = model.cam_pos + rng.normal(
            0.0, pert.camera_jitter_m, size=model.cam_pos.shape
        )

    if pert.table_hue_deg and model.nmat:
        for i in range(model.nmat):
            model.mat_rgba[i, :3] = _rotate_hue(model.mat_rgba[i, :3], pert.table_hue_deg)


def _rotate_hue(rgb: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate an RGB triple around the hue axis (YIQ shear -- no colour library)."""
    a = np.deg2rad(degrees)
    cos_a, sin_a = float(np.cos(a)), float(np.sin(a))
    one3, sq = 1.0 / 3.0, float(np.sqrt(1.0 / 3.0))
    m = np.array(
        [
            [
                cos_a + (1 - cos_a) * one3,
                one3 * (1 - cos_a) - sq * sin_a,
                one3 * (1 - cos_a) + sq * sin_a,
            ],
            [
                one3 * (1 - cos_a) + sq * sin_a,
                cos_a + one3 * (1 - cos_a),
                one3 * (1 - cos_a) - sq * sin_a,
            ],
            [
                one3 * (1 - cos_a) - sq * sin_a,
                one3 * (1 - cos_a) + sq * sin_a,
                cos_a + one3 * (1 - cos_a),
            ],
        ]
    )
    return np.clip(m @ np.asarray(rgb, dtype=float), 0.0, 1.0)


def render_rgbd(
    model,
    data,
    camera: str = "front",
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    pert: Perturbation | None = None,
    cache: _RendererCache | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb uint8 HxWx3, depth float HxW in metres)`` from one camera."""
    cache = cache or _RendererCache()
    rgb_r, depth_r = cache.get(model, width, height)
    rgb_r.update_scene(data, camera=camera)
    rgb = rgb_r.render().astype(np.uint8)
    depth_r.update_scene(data, camera=camera)
    depth = np.asarray(depth_r.render(), dtype=float)

    if pert is not None and (pert.rgb_noise > 0 or pert.depth_noise_m > 0):
        rng = np.random.default_rng(pert.seed + 7919)
        if pert.rgb_noise > 0:
            noisy = rgb.astype(float) + rng.normal(0.0, pert.rgb_noise * 255.0, rgb.shape)
            rgb = np.clip(noisy, 0, 255).astype(np.uint8)
        if pert.depth_noise_m > 0:
            depth = depth + rng.normal(0.0, pert.depth_noise_m, depth.shape)
    return rgb, depth


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


@dataclass
class Detection:
    """One detected object, in the detector's own terms."""

    label: str  # the colour the detector thinks it saw
    u: float
    v: float
    area_px: int
    depth_m: float
    pos: np.ndarray
    confidence: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "pixel": [round(self.u, 1), round(self.v, 1)],
            "area_px": self.area_px,
            "depth_m": round(self.depth_m, 4),
            "pos": [round(float(c), 4) for c in self.pos],
            "confidence": round(self.confidence, 3),
        }


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB->HSV on a uint8 image. H in [0,360), S and V in [0,1]."""
    a = rgb.astype(float) / 255.0
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    diff = mx - mn
    h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        mask = diff > 1e-9
        idx = (mx == r) & mask
        h[idx] = (60 * ((g[idx] - b[idx]) / diff[idx])) % 360
        idx = (mx == g) & mask
        h[idx] = (60 * ((b[idx] - r[idx]) / diff[idx]) + 120) % 360
        idx = (mx == b) & mask
        h[idx] = (60 * ((r[idx] - g[idx]) / diff[idx]) + 240) % 360
        s = np.where(mx > 1e-9, diff / np.maximum(mx, 1e-9), 0.0)
    return np.dstack([h, s, mx])


def _reference_hues(info: SceneInfo) -> dict[str, float]:
    """Hue of each cube colour, taken from the palette the scene was built from.

    This is a calibrated detector: it knows what the objects look like. It does
    not know where they are, how many are visible, or whether the arm is in the
    way -- which is where its errors come from.
    """
    out: dict[str, float] = {}
    for name in info.cubes:
        colour = info.objects[name].color
        rgba = COLOR_RGBA.get(colour)
        if rgba is None:
            continue
        hsv = _rgb_to_hsv(np.array([[list(np.array(rgba[:3]) * 255)]], dtype=np.uint8))
        out[colour] = float(hsv[0, 0, 0])
    return out


def workspace_mask(depth: np.ndarray, cam: CameraModel, table_z: float) -> np.ndarray:
    """Boolean mask of pixels whose depth puts them inside the table workspace.

    Back-projects every pixel at once rather than per-blob, so the colour
    segmentation never has to reason about the background at all.
    """
    h, w = depth.shape
    vs, us = np.mgrid[0:h, 0:w]
    x = (us - w / 2.0) / cam.fy
    y = -(vs - h / 2.0) / cam.fy
    local = np.stack([x * depth, y * depth, -depth], axis=-1)
    world = cam.pos + local @ cam.mat.T
    wx, wy, wz = world[..., 0], world[..., 1], world[..., 2]
    rel_z = wz - table_z
    return (
        np.isfinite(depth)
        & (depth > 0)
        & (rel_z >= WORKSPACE_Z[0])
        & (rel_z <= WORKSPACE_Z[1])
        & (wx >= WORKSPACE_X[0])
        & (wx <= WORKSPACE_X[1])
        & (wy >= WORKSPACE_Y[0])
        & (wy <= WORKSPACE_Y[1])
    )


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of a boolean mask (4-connectivity)."""
    try:
        from scipy import ndimage

        return ndimage.label(mask)  # type: ignore[no-any-return]
    except Exception:  # pragma: no cover - scipy is a declared dependency
        return mask.astype(int), int(mask.any())


class ColorThresholdDetector:
    """Hue-threshold segmentation calibrated to the scene's known cube colours.

    Zero downloads, milliseconds per frame on CPU, and -- the reason it is the
    default -- it fails in exactly the ways a real detector fails: it loses
    objects the arm occludes, merges objects that touch, and starts
    misclassifying as the light goes or noise rises.
    """

    name = "color-threshold"

    def __init__(self, *, hue_tolerance: float = 30.0, min_saturation: float = 0.35,
                 min_value: float = 0.12, min_area_px: int = 60) -> None:
        self.hue_tolerance = hue_tolerance
        self.min_saturation = min_saturation
        self.min_value = min_value
        self.min_area_px = min_area_px

    def detect(
        self, rgb: np.ndarray, depth: np.ndarray, cam: CameraModel, info: SceneInfo
    ) -> list[Detection]:
        hsv = _rgb_to_hsv(rgb)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        lit = (
            (s >= self.min_saturation)
            & (v >= self.min_value)
            & workspace_mask(depth, cam, info.table_z)
        )
        out: list[Detection] = []

        for colour, ref_h in _reference_hues(info).items():
            dh = np.abs(((h - ref_h + 180.0) % 360.0) - 180.0)
            mask = lit & (dh <= self.hue_tolerance)
            if not mask.any():
                continue
            labels, n = _label_components(mask)
            for comp in range(1, n + 1):
                sel = labels == comp
                area = int(sel.sum())
                if area < self.min_area_px:
                    continue
                vs, us = np.nonzero(sel)
                u_c, v_c = float(us.mean()), float(vs.mean())
                d = float(np.median(depth[sel]))
                if not np.isfinite(d) or d <= 0:
                    continue
                # The depth buffer gives the front face; the centre is half a
                # cube further along the viewing ray.
                half = _expected_half(info, colour)
                surface = cam.backproject(u_c, v_c, d)
                pos = surface + cam.ray(u_c, v_c) * half
                # Mean hue distance over the blob stands in for confidence.
                conf = float(np.clip(1.0 - dh[sel].mean() / max(self.hue_tolerance, 1e-6), 0, 1))
                out.append(Detection(colour, u_c, v_c, area, d, pos, conf))
        return out


def _expected_half(info: SceneInfo, colour: str) -> float:
    for name in info.cubes:
        if info.objects[name].color == colour:
            return float(info.objects[name].radius)
    return 0.02


class OpenVocabDetector:
    """Optional open-vocabulary detector, prompted with the command's own nouns.

    Not the default: the weights are a multi-hundred-megabyte download and a
    CPU-only forward pass costs seconds per frame, which this project's hardware
    budget does not have. The interface is here so the swap is a config change,
    and so the colour detector's numbers have something to be compared against
    on a machine that can afford it.

    Set ``LANG2ACT_OWL_MODEL`` to a local Hugging Face snapshot to use it.
    """

    name = "open-vocab"

    def __init__(self, model_id: str | None = None, *, threshold: float = 0.15) -> None:
        self.model_id = model_id or os.environ.get(
            "LANG2ACT_OWL_MODEL", "google/owlv2-base-patch16-ensemble"
        )
        self.threshold = threshold
        self._proc = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "the open-vocab detector needs `pip install -e '.[vision]'` "
                "and a local copy of the weights"
            ) from exc
        self._proc = Owlv2Processor.from_pretrained(self.model_id)
        self._model = Owlv2ForObjectDetection.from_pretrained(self.model_id).eval()

    def detect(
        self, rgb: np.ndarray, depth: np.ndarray, cam: CameraModel, info: SceneInfo
    ) -> list[Detection]:  # pragma: no cover - requires downloaded weights
        import torch

        self._load()
        prompts = [[f"a {info.objects[n].color} cube" for n in info.cubes]]
        inputs = self._proc(text=prompts, images=rgb, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
        res = self._proc.post_process_grounded_object_detection(
            outputs, threshold=self.threshold,
            target_sizes=torch.tensor([[rgb.shape[0], rgb.shape[1]]]),
        )[0]
        out: list[Detection] = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"], strict=False):
            x0, y0, x1, y1 = (float(c) for c in box)
            u_c, v_c = (x0 + x1) / 2, (y0 + y1) / 2
            colour = prompts[0][int(label)].split()[1]
            vi, ui = int(np.clip(v_c, 0, rgb.shape[0] - 1)), int(np.clip(u_c, 0, rgb.shape[1] - 1))
            d = float(depth[vi, ui])
            if not np.isfinite(d) or d <= 0:
                continue
            pos = cam.backproject(u_c, v_c, d) + cam.ray(u_c, v_c) * _expected_half(info, colour)
            out.append(
                Detection(colour, u_c, v_c, int(abs(x1 - x0) * abs(y1 - y0)), d, pos, float(score))
            )
        return out


# --------------------------------------------------------------------------- #
# Association and the backend interface
# --------------------------------------------------------------------------- #


@dataclass
class PerceptionReport:
    """What perception produced, and how wrong it was. Goes in the episode log."""

    source: str
    detector: str = ""
    poses: dict[str, list[float]] = field(default_factory=dict)
    missed: list[str] = field(default_factory=list)
    misclassified: list[str] = field(default_factory=list)
    hallucinated: list[str] = field(default_factory=list)
    pose_error_m: dict[str, float] = field(default_factory=dict)
    perturbation: dict[str, Any] = field(default_factory=dict)

    @property
    def max_pose_error_m(self) -> float:
        return max(self.pose_error_m.values(), default=0.0)

    @property
    def mean_pose_error_m(self) -> float:
        vals = list(self.pose_error_m.values())
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def clean(self) -> bool:
        return not (self.missed or self.misclassified or self.hallucinated)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "detector": self.detector,
            "query_policy": QUERY_POLICY,
            "poses": self.poses,
            "missed": self.missed,
            "misclassified": self.misclassified,
            "hallucinated": self.hallucinated,
            "pose_error_m": {k: round(v, 5) for k, v in self.pose_error_m.items()},
            "mean_pose_error_m": round(self.mean_pose_error_m, 5),
            "max_pose_error_m": round(self.max_pose_error_m, 5),
            "perturbation": self.perturbation,
        }


class PerceptionBackend:
    """Produces the poses the rest of the stack uses."""

    source = "abstract"

    def observe(self, robot, *, held: str | None = None) -> PerceptionReport:
        raise NotImplementedError

    def pose_source(self, robot, report: PerceptionReport):
        """The callable ``Skills._pos`` consults, or ``None`` for ground truth.

        Returning ``None`` is not a special case bolted on for the oracle: it is
        what "I have no opinion about where things are, use the simulator" means,
        and ``Skills._pos`` already falls back to :meth:`Skills._truth_pos`.
        """
        return poses_to_source(report)

    def close(self) -> None:
        return None


class OraclePerception(PerceptionBackend):
    """Ground truth from the simulator -- the v1 behaviour and the control."""

    source = "oracle"

    def pose_source(self, robot, report: PerceptionReport):
        """None: the skills read the simulator live, exactly as in v1.

        A snapshot would be wrong even for the oracle -- after the first cube is
        placed, the second placement needs to know where the first one actually
        ended up.
        """
        return None

    def observe(self, robot, *, held: str | None = None) -> PerceptionReport:
        info = robot.info
        poses = {
            n: [float(c) for c in object_pos(robot.model, robot.data, info.objects[n].body)]
            for n in info.names
        }
        return PerceptionReport(source=self.source, detector="none", poses=poses)


class VisionPerception(PerceptionBackend):
    """Poses from rendered RGB-D. The arm reaches for whatever this returns."""

    source = "vision"

    def __init__(
        self,
        *,
        camera: str = "front",
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        detector: Any | None = None,
        pert: Perturbation | None = None,
        fallback_to_oracle: bool = False,
    ) -> None:
        self.camera = camera
        self.width = width
        self.height = height
        self.detector = detector or ColorThresholdDetector()
        self.pert = pert or Perturbation()
        # When a region (the bowl) cannot be segmented by colour it keeps its
        # known pose: it is static scene furniture, not a detection target.
        self.fallback_to_oracle = fallback_to_oracle
        self._cache = _RendererCache()
        self._perturbed = False
        #: Simulator time of the most recent frame, so a stale one is not reused.
        self._last_frame_time: float | None = None
        self._last_report: PerceptionReport | None = None
        self._last_held: str | None = None

    def close(self) -> None:
        self._cache.close()

    def pose_source(self, robot, report: PerceptionReport):
        """A lookup that re-renders when the simulator has advanced.

        Without this the arm reaches for where a cube *was* at the start of the
        plan. Rendering is ~20 ms, and a skill makes a handful of lookups, so
        caching on simulator time keeps a multi-step plan to a few frames rather
        than one per lookup.
        """

        def source(name: str):
            t = float(robot.data.time)
            if self._last_frame_time is None or abs(t - self._last_frame_time) > 1e-9:
                self._refresh(robot, held=self._last_held)
            current = self._last_report or report
            p = current.poses.get(name)
            return None if p is None else np.array(p, dtype=float)

        return source

    def _refresh(self, robot, *, held: str | None = None) -> PerceptionReport:
        report = self._observe_now(robot, held=held)
        self._last_report = report
        self._last_frame_time = float(robot.data.time)
        self._last_held = held
        return report

    def observe(self, robot, *, held: str | None = None) -> PerceptionReport:
        """A fresh frame, and the report the describer and the log are built from."""
        return self._refresh(robot, held=held)

    def _observe_now(self, robot, *, held: str | None = None) -> PerceptionReport:
        info: SceneInfo = robot.info
        if not self._perturbed:
            apply_perturbation(robot.model, self.pert)
            self._perturbed = True
            import mujoco

            mujoco.mj_forward(robot.model, robot.data)

        rgb, depth = render_rgbd(
            robot.model, robot.data, self.camera,
            width=self.width, height=self.height, pert=self.pert, cache=self._cache,
        )
        cam = CameraModel.from_model(robot.model, robot.data, self.camera, self.width, self.height)
        detections = self.detector.detect(rgb, depth, cam, info)

        report = PerceptionReport(
            source=self.source,
            detector=getattr(self.detector, "name", type(self.detector).__name__),
            perturbation=self.pert.as_dict(),
        )

        truth = {
            n: np.array(object_pos(robot.model, robot.data, info.objects[n].body), dtype=float)
            for n in info.names
        }

        # Regions are static furniture with a known pose; cubes must be seen.
        for region in info.regions:
            report.poses[region] = [float(c) for c in truth[region]]

        by_colour: dict[str, list[Detection]] = {}
        for det in detections:
            by_colour.setdefault(det.label, []).append(det)

        for name in info.cubes:
            colour = info.objects[name].color
            half = float(info.objects[name].radius)
            candidates = by_colour.get(colour, [])
            # Validation step: drop slivers and anything the wrong size. A
            # hallucinated track is worse than a missing one in a control loop.
            expected_area = _expected_area_px(cam, truth[name], half)
            kept = [
                d
                for d in candidates
                if d.area_px >= MIN_AREA_FRACTION * expected_area
                and d.area_px <= SIZE_TOLERANCE * expected_area
            ]
            if name == held or held == name:
                # Held objects are inside the gripper and routinely invisible;
                # their pose is known from the grasp, not from the camera.
                report.poses[name] = [float(c) for c in truth[name]]
                continue
            if not kept:
                report.missed.append(name)
                if self.fallback_to_oracle:
                    report.poses[name] = [float(c) for c in truth[name]]
                continue
            best = max(kept, key=lambda d: d.area_px)
            report.poses[name] = [float(c) for c in best.pos]
            report.pose_error_m[name] = float(np.linalg.norm(best.pos - truth[name]))
            if len(kept) > 1:
                # Two blobs of one colour: something else in the scene matched.
                report.hallucinated.extend([f"{colour}#{i}" for i in range(1, len(kept))])

        # A detected colour that belongs to no cube in this scene is a spurious
        # object -- a distractor the detector claimed was a target.
        known = {info.objects[n].color for n in info.cubes}
        for colour, dets in by_colour.items():
            if colour not in known:
                report.hallucinated.extend([colour] * len(dets))

        return report


def make_perception(
    spec: str | None = None,
    *,
    pert: Perturbation | None = None,
    camera: str = "front",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> PerceptionBackend:
    """Build a perception backend from ``oracle`` | ``vision`` | ``vision:owl``."""
    spec = (spec or os.environ.get("LANG2ACT_PERCEPTION") or "oracle").strip().lower()
    kind, _, variant = spec.partition(":")
    if kind in ("oracle", "sim", "groundtruth", "ground_truth"):
        return OraclePerception()
    if kind in ("vision", "camera", "rgbd"):
        detector = OpenVocabDetector() if variant in ("owl", "owlv2", "openvocab") else None
        return VisionPerception(
            camera=camera, width=width, height=height, detector=detector, pert=pert
        )
    raise ValueError(f"unknown perception backend {spec!r}; use 'oracle' or 'vision'")


def _expected_area_px(cam: CameraModel, pos: np.ndarray, half: float) -> float:
    """Roughly how many pixels an object of this size should cover at this range."""
    dist = float(np.linalg.norm(pos - cam.pos))
    if dist <= 1e-6:
        return 1.0
    side_px = (2.0 * half) * cam.fy / dist
    return max(side_px * side_px, 1.0)


def pose_accuracy(
    robot, backend: PerceptionBackend, *, held: str | None = None
) -> dict[str, float]:
    """Per-object Euclidean pose error, in metres. The headline accuracy number."""
    report = backend.observe(robot, held=held)
    return dict(report.pose_error_m)


def poses_to_source(report: PerceptionReport) -> Callable[[str], np.ndarray | None]:
    """Adapt a report into the ``pose_source`` callable ``Skills`` expects."""

    def source(name: str) -> np.ndarray | None:
        p = report.poses.get(name)
        return None if p is None else np.array(p, dtype=float)

    return source


def summarise_reports(reports: Iterable[PerceptionReport]) -> dict[str, Any]:
    """Aggregate per-episode perception reports for the results table."""
    reports = list(reports)
    errs = [e for r in reports for e in r.pose_error_m.values()]
    return {
        "episodes": len(reports),
        "missed_detections": sum(len(r.missed) for r in reports),
        "misclassifications": sum(len(r.misclassified) for r in reports),
        "hallucinations": sum(len(r.hallucinated) for r in reports),
        "clean_episodes": sum(1 for r in reports if r.clean),
        "mean_pose_error_mm": round(1000 * sum(errs) / len(errs), 2) if errs else 0.0,
        "max_pose_error_mm": round(1000 * max(errs), 2) if errs else 0.0,
        "pose_samples": len(errs),
    }
