#!/usr/bin/env python3
"""Build the demo reel: one GIF across the behaviours that matter, plus stills.

    python scripts/make_demo.py                    # full reel -> results/demo-reel.gif
    python scripts/make_demo.py --only vision      # one clip
    python scripts/make_demo.py --contact-sheet    # a single PNG of key frames

Each clip is captioned with the command and the outcome, because a reel of an
arm moving tells a viewer nothing about whether the system understood anything.
The clarify and refuse clips are the ones worth watching: nothing moves, which
is the correct behaviour and is invisible without the caption.

The vision clip overlays the detector's own estimates on the camera image, which
is what makes the perception work legible in three seconds rather than three
paragraphs. Written as a GIF because that is what GitHub plays inline; MP4 needs
the optional `video` extra.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from lang2act.perception import (  # noqa: E402
    CameraModel,
    ColorThresholdDetector,
    OraclePerception,
    VisionPerception,
    render_rgbd,
)
from lang2act.robot import Robot  # noqa: E402
from lang2act.scene import SceneConfig  # noqa: E402

WIDTH, HEIGHT = 360, 270
FPS = 12
#: Simulator steps between captured frames. The sim runs at 500 Hz, so 25 gives
#: 20 captured frames per simulated second -- real time at FPS.
EVERY = 42
BAR = 40
#: GIF palette size. Below ~64 the cube colours start to band.
PALETTE = 96


class GifHook:
    """A step hook that collects frames for a GIF, at a fixed stride."""

    def __init__(self, model, camera: str = "front", every: int = EVERY) -> None:
        self.model = model
        self.camera = camera
        self.every = every
        self.frames: list[np.ndarray] = []
        self._n = 0
        self._renderer = None

    def _r(self):
        import mujoco

        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        return self._renderer

    def __call__(self, model, data) -> None:
        self._n += 1
        if self._n % self.every == 0:
            self.capture(model, data)

    def capture(self, model, data) -> None:
        r = self._r()
        r.update_scene(data, camera=self.camera)
        self.frames.append(r.render().astype(np.uint8))

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


def caption(frame: np.ndarray, title: str, subtitle: str, colour=(255, 255, 255)) -> np.ndarray:
    """Add a two-line caption bar under a frame."""
    h, w = frame.shape[:2]
    canvas = Image.new("RGB", (w, h + BAR), (14, 16, 20))
    canvas.paste(Image.fromarray(frame), (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((8, h + 6), title[:72], fill=colour)
    d.text((8, h + 24), subtitle[:84], fill=(150, 160, 175))
    return np.asarray(canvas)


def overlay_detections(robot, camera: str = "front") -> np.ndarray:
    """One frame with the detector's estimates drawn on it."""
    rgb, depth = render_rgbd(robot.model, robot.data, camera, width=WIDTH, height=HEIGHT)
    cam = CameraModel.from_model(robot.model, robot.data, camera, WIDTH, HEIGHT)
    dets = ColorThresholdDetector().detect(rgb, depth, cam, robot.info)
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    for det in dets:
        side = max(8.0, np.sqrt(det.area_px))
        box = [det.u - side / 2, det.v - side / 2, det.u + side / 2, det.v + side / 2]
        d.rectangle(box, outline=(255, 255, 0), width=2)
        d.text((box[0], max(0.0, box[1] - 12)),
               f"{det.label} {det.confidence:.2f}", fill=(255, 255, 0))
    return np.asarray(img)


def quantize(frames: list[np.ndarray], colours: int = PALETTE) -> list[Image.Image]:
    """Share one adaptive palette across the whole reel.

    Per-frame palettes make every frame a key frame and the file enormous; one
    shared palette lets the encoder store most frames as small diffs. That is
    the difference between a 90 MB reel and an 8 MB one.
    """
    base = Image.fromarray(frames[len(frames) // 2]).quantize(
        colors=colours, method=Image.MEDIANCUT
    )
    return [Image.fromarray(f).quantize(palette=base, dither=Image.NONE) for f in frames]


def hold(frames: list[np.ndarray], frame: np.ndarray, seconds: float = 1.0) -> None:
    frames.extend([frame] * max(1, int(seconds * FPS)))


def clip(
    command: str,
    *,
    seed: int,
    label: str,
    perception: str = "oracle",
    asr: str | None = None,
    constrain_vocab: bool = False,
) -> list[np.ndarray]:
    """Run one command in a robot we own, so our frame hook sees the motion."""
    from lang2act.executor import Executor
    from lang2act.skills import Skills

    frames: list[np.ndarray] = []
    robot = Robot.from_config(SceneConfig(seed=seed))
    hook = GifHook(robot.model)
    robot.hooks = [hook]
    perc = VisionPerception() if perception == "vision" else OraclePerception()
    try:
        hook.capture(robot.model, robot.data)
        hold(frames, caption(hook.frames[-1], command, "scene before"))
        start = len(hook.frames)

        skills = Skills(robot)
        ex = Executor(robot, skills, perception=perc)
        res = run_episode_with_hook(command, robot, skills, ex, asr, constrain_vocab)

        motion = hook.frames[start:]
        frames.extend(caption(f, command, f"{label} -- {res['detail']}") for f in motion)

        last = hook.frames[-1]
        ok = res["outcome"] == "success"
        colour = (120, 230, 140) if ok else (240, 200, 110)
        hold(frames, caption(last, command, f"{res['outcome']}: {res['detail']}", colour), 1.8)
    finally:
        hook.close()
        perc.close()
        robot.close()
    return frames


def run_episode_with_hook(command, robot, skills, ex, asr, constrain_vocab) -> dict:
    """Plan and execute inside an already-built robot, so our hook sees it."""
    from lang2act.planner import Planner
    from lang2act.voice import constrain_to_vocabulary
    from lang2act.voice import make_asr as _mk

    effective = command
    note = ""
    if asr:
        spoken = _mk(asr).transcribe(command, info=robot.info)
        if constrain_vocab:
            fixed, _ = constrain_to_vocabulary(spoken.text, robot.info)
            spoken.corrected = fixed
        effective = spoken.final
        note = f'heard "{effective}"'

    observation, aliases = ex.observe()
    planner = Planner()
    plan, _ = planner.plan(effective, observation, robot.info, aliases=aliases or None)
    if plan is None:
        return {"outcome": "invalid_plan", "detail": note or "no valid plan"}
    if plan.status == "clarify":
        return {"outcome": "clarify", "detail": (plan.question or "")[:70]}
    if plan.status == "infeasible":
        return {"outcome": "infeasible", "detail": (plan.reason or "")[:70]}
    steps = ex.run(plan, observation=observation, command=effective)
    ok = all(s.ok for s in steps)
    detail = note or f"{sum(s.ok for s in steps)}/{len(steps)} steps verified"
    return {"outcome": "success" if ok else "failure", "detail": detail}


CLIPS = {
    "simple": dict(command="put the red cube in the bowl", seed=1,
                   label="pick and place, every step verified"),
    "relational": dict(command="put the blue cube to the left of the green cube", seed=16,
                       label="relational placement"),
    "multi": dict(command="put all the cubes in the bowl", seed=21,
                  label="multi-object, a free slot per cube"),
    "clarify": dict(command="pick up the cube", seed=25,
                    label="ambiguous: asks, and nothing moves"),
    "refuse": dict(command="put the purple cube in the bowl", seed=28,
                   label="impossible: refuses with a reason, nothing moves"),
    "voice": dict(command="put the red cube in the bowl", seed=3,
                  label="spoken, WER 0.4, vocabulary-constrained",
                  asr="wer=0.4:content", constrain_vocab=True),
    "vision": dict(command="put the green cube in the bowl", seed=5,
                   label="poses from the camera, not the simulator",
                   perception="vision"),
}


def vision_still() -> np.ndarray:
    robot = Robot.from_config(SceneConfig(seed=5))
    try:
        import mujoco

        mujoco.mj_forward(robot.model, robot.data)
        frame = overlay_detections(robot)
        return caption(frame, "what the detector sees",
                       "colour segmentation in a depth-gated workspace volume",
                       (255, 255, 120))
    finally:
        robot.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", action="append", choices=sorted(CLIPS), default=None)
    p.add_argument("--out", type=Path, default=REPO / "results" / "demo-reel.gif")
    p.add_argument("--contact-sheet", action="store_true")
    args = p.parse_args(argv)

    names = args.only or ["simple", "relational", "multi", "clarify", "refuse",
                          "voice", "vision"]
    frames: list[np.ndarray] = []
    stills: list[np.ndarray] = []

    for name in names:
        print(f"-- {name}", flush=True)
        spec = dict(CLIPS[name])
        try:
            got = clip(**spec)
        except Exception as exc:  # a clip failing must not lose the whole reel
            print(f"   clip {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        frames.extend(got)
        if got:
            stills.append(got[len(got) // 2])

    if "vision" in names:
        still = vision_still()
        hold(frames, still, 2.0)
        stills.append(still)

    if not frames:
        print("no frames produced", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    quantized = quantize(frames)
    quantized[0].save(
        args.out,
        save_all=True,
        append_images=quantized[1:],
        duration=int(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=1,
    )
    size_mb = args.out.stat().st_size / 1e6
    print(
        f"wrote {args.out}  ({len(frames)} frames, "
        f"{len(frames) / FPS:.1f}s, {size_mb:.1f} MB)"
    )

    if args.contact_sheet and stills:
        cols = min(4, len(stills))
        rows = (len(stills) + cols - 1) // cols
        h, w = stills[0].shape[:2]
        sheet = Image.new("RGB", (cols * w, rows * h), (14, 16, 20))
        for i, s in enumerate(stills):
            sheet.paste(Image.fromarray(s), ((i % cols) * w, (i // cols) * h))
        path = args.out.with_name("demo-contact-sheet.png")
        sheet.save(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
