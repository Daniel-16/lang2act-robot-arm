"""Ablation axes: degrade what the planner is told, one channel at a time.

The README claims the precomputed spatial-facts block is what lifts relational
commands "from coin-flip to reliable". That is a claim about where the system's
competence lives, and until it is measured it is a guess. Likewise, a benchmark
that scores well with the scene description *removed* is measuring layout priors
rather than grounding -- the finding reported for several published
language-conditioned benchmarks.

Each ablation is a pure transform on the observation text (plus, for
``shuffled_names``, an alias map applied to the object enum and reversed on the
returned plan). Nothing below the planner changes, so any difference in success
is attributable to the information removed and nothing else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from typing import Any

from .scene import SceneInfo

#: Matches the "at x=+0.500, y=+0.100, z=+0.020" coordinate triple the describer
#: writes, including the two-value form used for regions.
_COORD_RE = re.compile(
    r",?\s*at x=[+-]?\d+\.\d+,\s*y=[+-]?\d+\.\d+(?:,\s*z=[+-]?\d+\.\d+)?"
)
_TCP_RE = re.compile(r",?\s*tool centre point at x=[+-]?\d+\.\d+,\s*y=[+-]?\d+\.\d+,\s*z=[+-]?\d+\.\d+")
_DISTANCE_RE = re.compile(r"\s*\d+\.\d+\s*m")

#: Names of every ablation axis, for CLI choices and report columns.
AXES = (
    "no_spatial_facts",
    "no_coordinates",
    "no_scene",
    "shuffled_names",
    "no_validator",
    "no_replan",
)


@dataclass(frozen=True)
class Ablation:
    """Which information channels are cut. All false = the full system."""

    no_spatial_facts: bool = False
    no_coordinates: bool = False
    no_scene: bool = False
    shuffled_names: bool = False
    no_validator: bool = False
    no_replan: bool = False

    @property
    def active(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name))

    @property
    def label(self) -> str:
        """``full`` or ``no_scene+no_replan`` -- the run-folder and column name."""
        return "+".join(self.active) if self.active else "full"

    def __bool__(self) -> bool:
        return bool(self.active)

    @classmethod
    def from_names(cls, names: list[str] | tuple[str, ...] | None) -> "Ablation":
        names = list(names or [])
        unknown = sorted(set(names) - set(AXES))
        if unknown:
            raise ValueError(f"unknown ablation axes: {unknown} (choose from {list(AXES)})")
        return cls(**{n: True for n in names})

    def as_dict(self) -> dict[str, bool]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# --------------------------------------------------------------------------- #
# Observation transforms
# --------------------------------------------------------------------------- #


def _strip_spatial_facts(text: str) -> str:
    """Drop the ``Spatial facts:`` block and everything under it."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        if line.startswith("Spatial facts:"):
            skipping = True
            continue
        if skipping:
            # The block is a run of "- " bullets; anything else ends it.
            if line.startswith("- ") or not line.strip():
                continue
            skipping = False
        out.append(line)
    return "\n".join(out).rstrip()


def _strip_coordinates(text: str) -> str:
    """Remove numeric poses, keeping the qualitative state ("on the table")."""
    text = _TCP_RE.sub("", text)
    text = _COORD_RE.sub("", text)
    # Distances inside the spatial-facts block are coordinates by another name.
    text = _DISTANCE_RE.sub("", text)
    # The describer leaves ", on the table" style tails; tidy doubled commas.
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"\s+,", ",", text)
    return text


_ALIAS_PROSE = {
    "red": "a red one",
    "green": "a green one",
    "blue": "a blue one",
}


def alias_map(info: SceneInfo) -> dict[str, str]:
    """``{"object_1": "red_cube", ...}`` in the scene's own declared order.

    Deterministic in the scene, so an episode is reproducible. The point is to
    break the lexical shortcut: with ``red_cube`` in the enum a model can match
    "red" in the command straight to a name without grounding anything.
    """
    out: dict[str, str] = {}
    for i, name in enumerate(info.cubes, start=1):
        out[f"object_{i}"] = name
    for i, name in enumerate(info.regions, start=1):
        out[f"container_{i}"] = name
    return out


def _apply_aliases(text: str, aliases: dict[str, str]) -> str:
    """Rewrite real names to aliases, keeping colour available only in prose."""
    for alias, real in aliases.items():
        text = re.sub(rf"\b{re.escape(real)}\b", alias, text)
    return text


def transform_observation(
    observation: str, info: SceneInfo, abl: Ablation
) -> tuple[str, dict[str, str]]:
    """``(observation, aliases)`` after applying every active axis.

    ``aliases`` maps the names the planner will see back to real object names;
    empty unless ``shuffled_names`` is set.
    """
    if abl.no_scene:
        text = (
            "No scene information is available. You have not been told what "
            "objects are present or where they are."
        )
    else:
        text = observation
        if abl.no_spatial_facts:
            text = _strip_spatial_facts(text)
        if abl.no_coordinates:
            text = _strip_coordinates(text)

    aliases: dict[str, str] = {}
    if abl.shuffled_names:
        aliases = alias_map(info)
        if not abl.no_scene:
            text = _apply_aliases(text, aliases)
    return text, aliases


def visible_names(info: SceneInfo, aliases: dict[str, str]) -> list[str]:
    """The object enum shown to the planner: aliases if shuffled, else real."""
    if not aliases:
        return list(info.names)
    return list(aliases.keys())


def deadlias_payload(payload: Any, aliases: dict[str, str]) -> Any:
    """Rewrite alias names back to real names anywhere in a parsed plan.

    Applied before validation, so the validator and every layer below it only
    ever sees real object names and needs no knowledge that an ablation is on.
    """
    if not aliases:
        return payload
    if isinstance(payload, str):
        return aliases.get(payload, payload)
    if isinstance(payload, list):
        return [deadlias_payload(v, aliases) for v in payload]
    if isinstance(payload, dict):
        return {k: deadlias_payload(v, aliases) for k, v in payload.items()}
    return payload
