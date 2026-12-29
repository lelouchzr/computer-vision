"""Difficult shots: each scenario exaggerates one defect of the photo, "mixed" combines several."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shot:
    """Changes made to the usual shot. The default values change nothing."""

    tilt: float | None = None  # degrees between the camera and the vertical
    azimuth: float | None = None  # degrees, side of the page where the photographer stands
    roll: float | None = None  # degrees, rotation of the phone
    coverage: float | None = None  # share of the frame taken by the grid
    defocus: float = 0.0  # added blur, in pixels for a 2000 pixel photo
    motion: float = 0.0  # length of the camera shake, same unit
    exposure: float = 1.0  # less than 1: photo too dark
    noise: float = 1.0  # multiplies the variance of the sensor noise
    shadow: float = 0.0  # share of the light removed by a hard shadow across the grid
    glare: float = 0.0  # strength of a reflection on the grid
    detail: float = 1.0  # less than 1: photo shrunk then enlarged, like by a messaging app
    quality: int | None = None  # JPEG quality


def _angle(rng) -> dict:
    return {"tilt": rng.uniform(35, 55), "azimuth": rng.uniform(0, 360)}


def _rotated(rng) -> dict:
    return {"roll": rng.uniform(25, 335)}


def _far(rng) -> dict:
    return {"coverage": rng.uniform(0.35, 0.55)}


def _blurry(rng) -> dict:
    return {"defocus": rng.uniform(1.5, 3.5)}


def _shaken(rng) -> dict:
    return {"motion": rng.uniform(6, 14)}


def _dark(rng) -> dict:
    return {"exposure": rng.uniform(0.08, 0.3), "noise": 10 ** rng.uniform(0.3, 1.0)}


def _harsh_light(rng) -> dict:
    return {"shadow": rng.uniform(0.6, 0.85), "glare": rng.uniform(0.3, 0.9)}


def _compressed(rng) -> dict:
    return {"detail": rng.uniform(0.35, 0.55), "quality": int(rng.integers(12, 35))}


DEFECTS = {
    "angle": _angle,
    "rotated": _rotated,
    "far": _far,
    "blurry": _blurry,
    "shaken": _shaken,
    "dark": _dark,
    "harsh_light": _harsh_light,
    "compressed": _compressed,
}
SCENARIOS = ("usual", *DEFECTS, "mixed")


def draw_shot(scenario: str, rng: np.random.Generator) -> Shot:
    if scenario == "usual":
        return Shot()
    if scenario != "mixed":
        return Shot(**DEFECTS[scenario](rng))
    # Several defects at once, each one milder so that a person can still read the grid.
    names = rng.choice([name for name in DEFECTS if name != "rotated"], int(rng.integers(2, 4)), replace=False)
    changes: dict = {}
    for name in names:
        changes |= DEFECTS[name](rng)
    usual = {"tilt": 14, "coverage": 0.8, "quality": 60}
    milder = {k: v if k == "azimuth" else (v + usual.get(k, getattr(Shot, k, 0) or 0)) / 2 for k, v in changes.items()}
    if "quality" in milder:
        milder["quality"] = int(milder["quality"])
    return Shot(**milder)
