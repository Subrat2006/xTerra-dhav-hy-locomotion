"""Outdoor sub-terrains for DHAV-1W: a mixed course, grass relief and jump ramps.

``HfOutdoorCourseTerrainCfg`` puts everything on one tile, as real ground does:
rolling hills to climb and descend, bumps, small ledges to drop off, rocks and
kicker ramps, with rough patches scattered over it. All of it grows with difficulty.

``HfRoughPatchesTerrainCfg`` is gentle ground broken up by larger rough patches,
so that the robot keeps meeting a sudden change of surface at speed.

``HfGrassTerrainCfg`` is a lawn-like version of that course: lumpy ground with
gentle rises and no rocks or ramps. Its softness, drag and grip are set separately
by the ``surface_spectrum`` reset event, since a heightfield only describes shape.

``BoxJumpRampsTerrainCfg`` scatters kicker ramps that end in a sharp edge. Driven
at speed they throw the robot into the air, so it must absorb a landing; driven
from behind they are a plain step up. Real boxes keep that edge sharp, whereas a
0.2 m heightfield would smooth it into a slope.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

_GRASS_RGBA = (0.42, 0.72, 0.25, 1.0)
_FLOOR_RGBA = (0.45, 0.45, 0.45, 1.0)
_RAMP_RGBA = (0.80, 0.55, 0.15, 1.0)
_PLATE_THICKNESS = 0.02
_FLOOR_THICKNESS = 1.0
_COURSE_RGBA = (0.42, 0.36, 0.26, 1.0)
_ROCK_RGBA = (0.38, 0.38, 0.36, 1.0)
_ROCK_SINK = 0.15
_PATCH_RGBA = (0.33, 0.30, 0.27, 1.0)
_EDGE_BLEND_M = 1.5
_PATCH_CELL_M = 3.0
"""Spacing of the noise that shapes the patches; they come out a few metres wide."""
_PATCH_EDGE = 0.1


def _smooth_noise(rng, shape, cell_px: int) -> np.ndarray:
    """Random noise in [-1, 1], interpolated from a grid of ``cell_px`` spacing."""
    rows = np.arange(shape[0]) / cell_px
    cols = np.arange(shape[1]) / cell_px
    coarse = rng.uniform(-1.0, 1.0, (shape[0] // cell_px + 2, shape[1] // cell_px + 2))
    r0, c0 = rows.astype(int), cols.astype(int)
    fr = (rows - r0)[:, None]
    fc = (cols - c0)[None, :]
    fr, fc = fr * fr * (3 - 2 * fr), fc * fc * (3 - 2 * fc)
    top = coarse[np.ix_(r0, c0)] * (1 - fc) + coarse[np.ix_(r0, c0 + 1)] * fc
    low = coarse[np.ix_(r0 + 1, c0)] * (1 - fc) + coarse[np.ix_(r0 + 1, c0 + 1)] * fc
    return top * (1 - fr) + low * fr


@dataclass(kw_only=True)
class HfOutdoorCourseTerrainCfg(SubTerrainCfg):
    """Rolling ground with bumps, ledges, rocks and ramps on one tile.

    The tile edges sit at z = 0 so it meets its neighbours, and the spawn point
    is flat. Each ``*_range`` goes from difficulty 0 to difficulty 1.
    """

    hill_range: tuple[float, float] = (0.05, 0.7)
    """Height of the rolling hills, in metres."""
    hill_wavelength_m: float = 12.0
    bump_range: tuple[float, float] = (0.005, 0.05)
    """Height of small bumps, in metres."""
    ledge_range: tuple[float, float] = (0.0, 0.15)
    """Height of ledges formed on the hillsides, in metres."""
    patch_height_range: tuple[float, float] = (0.015, 0.06)
    """Peak height of the rough patches, in metres."""
    patch_coverage_range: tuple[float, float] = (0.2, 0.35)
    """Share of the tile covered by rough patches."""
    num_rocks: int = 20
    rock_height_range: tuple[float, float] = (0.02, 0.12)
    rock_size_range: tuple[float, float] = (0.15, 0.5)
    num_ramps: int = 6
    ramp_height_range: tuple[float, float] = (0.03, 0.12)
    platform_width: float = 3.0
    horizontal_scale: float = 0.2
    color: tuple[float, float, float, float] = _COURSE_RGBA

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        d = float(difficulty)
        lerp = lambda band: band[0] + d * (band[1] - band[0])
        sx, sy = float(self.size[0]), float(self.size[1])
        scale = self.horizontal_scale
        n_rows, n_cols = round(sy / scale) + 1, round(sx / scale) + 1

        hill_cell = max(round(self.hill_wavelength_m / 2.0 / scale), 1)
        relief = _smooth_noise(rng, (n_rows, n_cols), hill_cell)
        heights = lerp(self.hill_range) * relief

        # Terracing only the upper hillsides leaves ledges with smooth ground
        # between them.
        ledge = lerp(self.ledge_range)
        if ledge > 0.0:
            terraced = np.floor(heights / ledge) * ledge
            heights = np.where(relief > 0.1, terraced, heights)
        heights += lerp(self.bump_range) * _smooth_noise(rng, (n_rows, n_cols), 3)

        patch_height = lerp(self.patch_height_range)
        if patch_height > 0.0:
            shape = _smooth_noise(rng, (n_rows, n_cols), round(_PATCH_CELL_M / scale))
            threshold = float(np.quantile(shape, 1.0 - lerp(self.patch_coverage_range)))
            inside = np.clip((shape - threshold) / _PATCH_EDGE, 0.0, 1.0)
            heights += patch_height * inside * rng.uniform(-1.0, 1.0, (n_rows, n_cols))

        # Blend to z = 0 at the edges and over the spawn platform.
        ys, xs = np.mgrid[0:n_rows, 0:n_cols] * scale
        to_edge = np.minimum.reduce([xs, sx - xs, ys, sy - ys])
        from_spawn = np.maximum(np.abs(xs - sx / 2.0), np.abs(ys - sy / 2.0))
        blend = np.minimum(
            np.clip(to_edge / _EDGE_BLEND_M, 0.0, 1.0),
            np.clip((from_spawn - self.platform_width / 2.0) / _EDGE_BLEND_M, 0.0, 1.0),
        )
        heights *= blend

        low, high = float(heights.min()), float(heights.max())
        span = max(high - low, 1e-3)
        field = spec.add_hfield(
            name=f"hfield_{uuid.uuid4().hex}",
            size=[sx / 2.0, sy / 2.0, span, span],
            nrow=n_rows,
            ncol=n_cols,
            userdata=((heights - low) / span).flatten().astype(np.float32).tolist(),
        )
        ground = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=field.name,
            pos=[sx / 2.0, sy / 2.0, low],
        )
        geometries = [TerrainGeometry(geom=ground, hfield=field, color=self.color)]

        def ground_z(x: float, y: float) -> float:
            return float(heights[int(round(y / scale)), int(round(x / scale))])

        def clear_spot(margin: float) -> tuple[float, float] | None:
            x = rng.uniform(margin, sx - margin)
            y = rng.uniform(margin, sy - margin)
            clear = self.platform_width / 2.0 + margin
            if abs(x - sx / 2.0) < clear and abs(y - sy / 2.0) < clear:
                return None
            return x, y

        rock_height = lerp(self.rock_height_range)
        for _ in range(int(self.num_rocks * (0.5 + 0.5 * d))):
            half_x, half_y = rng.uniform(*self.rock_size_range, 2) / 2.0
            spot = clear_spot(max(half_x, half_y) + _EDGE_BLEND_M)
            if spot is None:
                continue
            top = ground_z(*spot) + rock_height * rng.uniform(0.6, 1.0)
            half_z = (rock_height + _ROCK_SINK) / 2.0
            yaw = rng.uniform(-math.pi, math.pi)
            rock = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(half_x, half_y, half_z),
                pos=(spot[0], spot[1], top - half_z),
                quat=(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
            )
            geometries.append(TerrainGeometry(geom=rock, color=_ROCK_RGBA))

        ramp_height = lerp(self.ramp_height_range)
        for _ in range(self.num_ramps):
            angle = math.radians(rng.uniform(10.0, 20.0))
            width = rng.uniform(1.0, 2.5)
            yaw = rng.uniform(-math.pi, math.pi)
            run = ramp_height / math.tan(angle)
            spot = clear_spot(run + width + _EDGE_BLEND_M)
            if spot is None:
                continue
            geometries += _add_ramp(
                body, spot[0], spot[1], yaw, angle, run, width, ramp_height,
                base_z=ground_z(*spot),
            )

        return TerrainOutput(
            origin=np.array([sx / 2.0, sy / 2.0, 0.0]), geometries=geometries
        )


@dataclass(kw_only=True)
class HfGrassTerrainCfg(HfOutdoorCourseTerrainCfg):
    """Lumpy green ground with gentle rises."""

    hill_range: tuple[float, float] = (0.03, 0.2)
    bump_range: tuple[float, float] = (0.015, 0.05)
    ledge_range: tuple[float, float] = (0.0, 0.0)
    patch_height_range: tuple[float, float] = (0.0, 0.0)
    num_rocks: int = 0
    num_ramps: int = 0
    color: tuple[float, float, float, float] = _GRASS_RGBA


@dataclass(kw_only=True)
class HfRoughPatchesTerrainCfg(HfOutdoorCourseTerrainCfg):
    """Gentle ground with large rough patches."""

    hill_range: tuple[float, float] = (0.02, 0.1)
    bump_range: tuple[float, float] = (0.005, 0.015)
    ledge_range: tuple[float, float] = (0.0, 0.0)
    patch_height_range: tuple[float, float] = (0.02, 0.09)
    patch_coverage_range: tuple[float, float] = (0.35, 0.6)
    num_rocks: int = 0
    num_ramps: int = 0
    color: tuple[float, float, float, float] = _PATCH_RGBA


@dataclass(kw_only=True)
class BoxJumpRampsTerrainCfg(SubTerrainCfg):
    """Randomly placed and aimed ramps on flat ground."""

    num_ramps: int = 24
    """Ramps per tile."""
    height_range: tuple[float, float] = (0.03, 0.12)
    """Height of the ramp's top edge, from difficulty 0 to 1, in metres."""
    angle_deg_range: tuple[float, float] = (10.0, 20.0)
    """Ramp angle, drawn per ramp."""
    width_range: tuple[float, float] = (1.0, 3.0)
    """Ramp width across the direction of travel, in metres."""
    platform_width: float = 3.0
    """Side of the ramp-free square around the spawn point, in metres."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        low, high = self.height_range
        height = low + float(difficulty) * (high - low)

        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, _FLOOR_THICKNESS / 2.0),
            pos=(sx / 2.0, sy / 2.0, -_FLOOR_THICKNESS / 2.0),
        )
        geometries = [TerrainGeometry(geom=floor, color=_FLOOR_RGBA)]

        for _ in range(self.num_ramps):
            angle = math.radians(rng.uniform(*self.angle_deg_range))
            width = rng.uniform(*self.width_range)
            yaw = rng.uniform(-math.pi, math.pi)
            run = height / math.tan(angle)
            margin = run + width

            x = rng.uniform(margin, sx - margin)
            y = rng.uniform(margin, sy - margin)
            clear = self.platform_width / 2.0 + margin
            if abs(x - sx / 2.0) < clear and abs(y - sy / 2.0) < clear:
                continue

            geometries += _add_ramp(body, x, y, yaw, angle, run, width, height)

        origin = np.array([sx / 2.0, sy / 2.0, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)


def _add_ramp(
    body, x, y, yaw, angle, run, width, height, base_z: float = 0.0
) -> list[TerrainGeometry]:
    """Add a sloped plate rising from (x, y), and a wall that closes its high end."""
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    length = height / math.sin(angle)
    mid = run / 2.0
    half_thick = _PLATE_THICKNESS / 2.0
    # The plate is lowered by half its thickness so its top face is the ramp.
    plate = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(length / 2.0, width / 2.0, half_thick),
        pos=(
            x + cos_yaw * (mid + half_thick * math.sin(angle)),
            y + sin_yaw * (mid + half_thick * math.sin(angle)),
            base_z + height / 2.0 - half_thick * math.cos(angle),
        ),
    )
    # Yaw about z, then pitch up about the ramp's own y axis.
    half_yaw, half_pitch = yaw / 2.0, -angle / 2.0
    plate.quat = np.array([
        math.cos(half_yaw) * math.cos(half_pitch),
        -math.sin(half_yaw) * math.sin(half_pitch),
        math.cos(half_yaw) * math.sin(half_pitch),
        math.sin(half_yaw) * math.cos(half_pitch),
    ])

    # The wall reaches below the base so that hills cannot expose a gap.
    wall_half_z = (height + _ROCK_SINK) / 2.0
    wall = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(half_thick, width / 2.0, wall_half_z),
        pos=(
            x + cos_yaw * run,
            y + sin_yaw * run,
            base_z + height - wall_half_z,
        ),
    )
    wall.quat = np.array([math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])
    return [
        TerrainGeometry(geom=plate, color=_RAMP_RGBA),
        TerrainGeometry(geom=wall, color=_RAMP_RGBA),
    ]
