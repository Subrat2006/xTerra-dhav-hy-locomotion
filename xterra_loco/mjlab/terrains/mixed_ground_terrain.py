"""Sub-terrains for surface changes, small cliffs, potholes and rough slopes.

``SurfacePatchworkTerrainCfg`` is flat ground tiled with patches of different
surface, from grass to wet marble. Each patch is a box with contact priority 2, so
its grip, rolling resistance and softness override the wheel's own values. A blind
robot then meets surface changes at speed with no warning.

``BoxLedgesTerrainCfg`` scatters raised, rotated plateaus with sharp edges, a few
centimetres to 15 cm high. Where they overlap they form steps, and driving off one
is a small cliff down. Real boxes keep the edges sharp; a 0.2 m heightfield would
smooth them into ramps.

``HfPotholesTerrainCfg`` is bumpy ground with small holes. At the 0.2 m heightfield
spacing a hole's wall slopes over about one cell; holes are 0.3-0.8 m wide.

``HfRoughSlopeTerrainCfg`` is a pyramid slope, up or down, with bumps and potholes
on its faces.

Every ``*_range`` goes from difficulty 0 to difficulty 1, and the spawn point is
always flat.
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

from xterra_loco.mjlab.terrains import surfaces
from xterra_loco.mjlab.terrains.outdoor_terrain import _smooth_noise

_FLOOR_THICKNESS = 1.0
_LEDGE_RGBA = (0.55, 0.52, 0.48, 1.0)
_LEDGE_FLOOR_RGBA = (0.45, 0.45, 0.45, 1.0)
_POTHOLE_RGBA = (0.36, 0.33, 0.30, 1.0)
_SLOPE_RGBA = (0.46, 0.40, 0.30, 1.0)
_EDGE_BLEND_M = 1.5
_PLATE_PRIORITY = 2
"""Above the wheels' priority 1, so the plate's contact parameters are used."""


def _lerp(band: tuple[float, float], d: float) -> float:
    return band[0] + d * (band[1] - band[0])


def _grid(sx: float, sy: float, scale: float):
    """Heightfield grid size and the x, y coordinates of every cell, in metres."""
    n_rows, n_cols = round(sy / scale) + 1, round(sx / scale) + 1
    ys, xs = np.mgrid[0:n_rows, 0:n_cols] * scale
    return n_rows, n_cols, xs, ys


def _away_mask(xs, ys, sx: float, sy: float, platform: float) -> np.ndarray:
    """1 away from the tile edges and the spawn square, easing to 0 at both."""
    to_edge = np.minimum.reduce([xs, sx - xs, ys, sy - ys])
    from_spawn = np.maximum(np.abs(xs - sx / 2.0), np.abs(ys - sy / 2.0))
    return np.minimum(
        np.clip(to_edge / _EDGE_BLEND_M, 0.0, 1.0),
        np.clip((from_spawn - platform / 2.0) / _EDGE_BLEND_M, 0.0, 1.0),
    )


def _potholes(
    rng, xs, ys, count: int, radius_range, depth: float, scale: float
) -> np.ndarray:
    """Depth map (<= 0) of ``count`` round holes with near-vertical walls."""
    holes = np.zeros_like(xs)
    if depth <= 0.0:
        return holes
    sx, sy = float(xs.max()), float(ys.max())
    for _ in range(count):
        r = rng.uniform(*radius_range)
        cx, cy = rng.uniform(r, sx - r), rng.uniform(r, sy - r)
        dist = np.hypot(xs - cx, ys - cy)
        # Full depth inside, a wall one cell wide at the rim.
        inside = np.clip((r - dist) / scale + 0.5, 0.0, 1.0)
        holes = np.minimum(holes, -depth * rng.uniform(0.6, 1.0) * inside)
    return holes


def _add_hfield(spec, body, heights: np.ndarray, sx: float, sy: float, color):
    """Add ``heights`` (metres) as a heightfield covering the tile."""
    n_rows, n_cols = heights.shape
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
    return TerrainGeometry(geom=ground, hfield=field, color=color)


def _add_floor(body, sx: float, sy: float):
    """A box whose top face is the whole tile at z = 0."""
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(sx / 2.0, sy / 2.0, _FLOOR_THICKNESS / 2.0),
        pos=(sx / 2.0, sy / 2.0, -_FLOOR_THICKNESS / 2.0),
    )


@dataclass(kw_only=True)
class SurfacePatchworkTerrainCfg(SubTerrainCfg):
    """Flat ground made of patches of grass, stone and marble."""

    cell_m: float = 2.0
    """Patch outline resolution. Finer cells mean many more boxes to collide with."""
    patch_m: float = 6.0
    """Typical patch size."""
    num_levels: int = 5
    """Steps on the grass-to-marble scale used on one tile."""
    wet_frac_range: tuple[float, float] = (0.05, 0.2)
    """Share of the tile that is wet marble."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        d = float(difficulty)
        sx, sy = float(self.size[0]), float(self.size[1])
        nx, ny = int(round(sx / self.cell_m)), int(round(sy / self.cell_m))
        cell_x, cell_y = sx / nx, sy / ny

        # Smooth noise, ranked so every level covers about the same area.
        noise = _smooth_noise(rng, (ny, nx), max(round(self.patch_m / self.cell_m), 1))
        ranks = noise.flatten().argsort().argsort().reshape(noise.shape) / noise.size
        labels = np.minimum((ranks * self.num_levels).astype(int), self.num_levels - 1)
        wet_noise = _smooth_noise(rng, (ny, nx), max(round(self.patch_m / self.cell_m), 1))
        wet_cut = np.quantile(wet_noise, 1.0 - _lerp(self.wet_frac_range, d))
        wet_label = self.num_levels
        labels = np.where(wet_noise > wet_cut, wet_label, labels)

        # One surface per label for the whole tile.
        props = {}
        for label in range(self.num_levels + 1):
            u = {name: rng.uniform() for name in surfaces.PROPERTIES}
            if label == wet_label:
                props[label] = (surfaces.wet(u), surfaces.color(1.0, is_wet=True))
            else:
                s = label / max(self.num_levels - 1, 1)
                props[label] = (surfaces.blend(s, u), surfaces.color(s))

        geometries = []
        for (r0, c0, r1, c1), label in _merge_rectangles(labels):
            surface, rgba = props[label]
            w, h = (c1 - c0) * cell_x, (r1 - r0) * cell_y
            plate = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(w / 2.0, h / 2.0, _FLOOR_THICKNESS / 2.0),
                pos=(c0 * cell_x + w / 2.0, r0 * cell_y + h / 2.0, -_FLOOR_THICKNESS / 2.0),
            )
            plate.priority = _PLATE_PRIORITY
            plate.condim = 6
            plate.friction = [surface["grip"], surface["torsion"], surface["rolling"]]
            plate.solref = [surface["softness"], 1.0]
            geometries.append(TerrainGeometry(geom=plate, color=rgba))

        return TerrainOutput(
            origin=np.array([sx / 2.0, sy / 2.0, 0.0]), geometries=geometries
        )


def _merge_rectangles(labels: np.ndarray):
    """Cover a label grid with rectangles of one label each, greedily.

    Yields ``((row0, col0, row1, col1), label)`` with exclusive ends.
    """
    used = np.zeros(labels.shape, dtype=bool)
    n_rows, n_cols = labels.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if used[r, c]:
                continue
            label = labels[r, c]
            c1 = c + 1
            while c1 < n_cols and not used[r, c1] and labels[r, c1] == label:
                c1 += 1
            r1 = r + 1
            while r1 < n_rows and np.all(
                (labels[r1, c:c1] == label) & ~used[r1, c:c1]
            ):
                r1 += 1
            used[r:r1, c:c1] = True
            yield (r, c, r1, c1), label


@dataclass(kw_only=True)
class BoxLedgesTerrainCfg(SubTerrainCfg):
    """Raised, rotated plateaus with sharp edges on flat ground."""

    num_plateaus: int = 30
    size_range: tuple[float, float] = (1.5, 5.0)
    """Plateau side lengths, drawn per side."""
    height_range: tuple[float, float] = (0.02, 0.15)
    """Tallest plateau, from difficulty 0 to 1. Each draws 30-100% of it."""
    platform_width: float = 3.0
    """Side of the clear square around the spawn point."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        top = _lerp(self.height_range, float(difficulty))
        geometries = [TerrainGeometry(geom=_add_floor(body, sx, sy), color=_LEDGE_FLOOR_RGBA)]

        for _ in range(self.num_plateaus):
            half_x, half_y = rng.uniform(*self.size_range, 2) / 2.0
            reach = math.hypot(half_x, half_y)
            x = rng.uniform(reach, sx - reach)
            y = rng.uniform(reach, sy - reach)
            # Keep the plateau's bounding circle off the spawn square.
            gap_x = max(abs(x - sx / 2.0) - self.platform_width / 2.0, 0.0)
            gap_y = max(abs(y - sy / 2.0) - self.platform_width / 2.0, 0.0)
            if math.hypot(gap_x, gap_y) < reach:
                continue
            height = top * rng.uniform(0.3, 1.0)
            half_z = (height + _FLOOR_THICKNESS) / 2.0
            yaw = rng.uniform(-math.pi, math.pi)
            plateau = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(half_x, half_y, half_z),
                pos=(x, y, height - half_z),
                quat=(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
            )
            geometries.append(TerrainGeometry(geom=plateau, color=_LEDGE_RGBA))

        return TerrainOutput(
            origin=np.array([sx / 2.0, sy / 2.0, 0.0]), geometries=geometries
        )


@dataclass(kw_only=True)
class HfPotholesTerrainCfg(SubTerrainCfg):
    """Bumpy ground with small round holes."""

    bump_range: tuple[float, float] = (0.01, 0.04)
    """Height of the bumps, in metres."""
    bump_cell_m: float = 0.6
    """Bump spacing."""
    pothole_count_range: tuple[float, float] = (15.0, 70.0)
    pothole_radius_range: tuple[float, float] = (0.15, 0.4)
    pothole_depth_range: tuple[float, float] = (0.03, 0.12)
    platform_width: float = 3.0
    horizontal_scale: float = 0.2

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        d = float(difficulty)
        sx, sy = float(self.size[0]), float(self.size[1])
        scale = self.horizontal_scale
        n_rows, n_cols, xs, ys = _grid(sx, sy, scale)

        cell = max(round(self.bump_cell_m / scale), 1)
        heights = _lerp(self.bump_range, d) * _smooth_noise(rng, (n_rows, n_cols), cell)
        heights += _potholes(
            rng, xs, ys,
            int(_lerp(self.pothole_count_range, d)),
            self.pothole_radius_range,
            _lerp(self.pothole_depth_range, d),
            scale,
        )
        heights *= _away_mask(xs, ys, sx, sy, self.platform_width)

        geometries = [_add_hfield(spec, body, heights, sx, sy, _POTHOLE_RGBA)]
        return TerrainOutput(
            origin=np.array([sx / 2.0, sy / 2.0, 0.0]), geometries=geometries
        )


@dataclass(kw_only=True)
class HfRoughSlopeTerrainCfg(SubTerrainCfg):
    """A pyramid slope, up or down at random, with bumps and potholes on it."""

    slope_deg_range: tuple[float, float] = (5.0, 20.0)
    bump_range: tuple[float, float] = (0.005, 0.03)
    bump_cell_m: float = 0.6
    pothole_count_range: tuple[float, float] = (0.0, 30.0)
    pothole_radius_range: tuple[float, float] = (0.15, 0.35)
    pothole_depth_range: tuple[float, float] = (0.02, 0.08)
    inverted_prob: float = 0.5
    """Chance that the tile is a pit rather than a hill."""
    platform_width: float = 3.0
    horizontal_scale: float = 0.2

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        d = float(difficulty)
        sx, sy = float(self.size[0]), float(self.size[1])
        scale = self.horizontal_scale
        n_rows, n_cols, xs, ys = _grid(sx, sy, scale)

        slope = math.tan(math.radians(_lerp(self.slope_deg_range, d)))
        to_edge = np.minimum.reduce([xs, sx - xs, ys, sy - ys])
        rise = (min(sx, sy) - self.platform_width) / 2.0
        heights = slope * np.clip(to_edge, 0.0, rise)
        if rng.uniform() < self.inverted_prob:
            heights = -heights

        cell = max(round(self.bump_cell_m / scale), 1)
        texture = _lerp(self.bump_range, d) * _smooth_noise(rng, (n_rows, n_cols), cell)
        texture += _potholes(
            rng, xs, ys,
            int(_lerp(self.pothole_count_range, d)),
            self.pothole_radius_range,
            _lerp(self.pothole_depth_range, d),
            scale,
        )
        heights += texture * _away_mask(xs, ys, sx, sy, self.platform_width)

        centre_z = float(heights[n_rows // 2, n_cols // 2])
        geometries = [_add_hfield(spec, body, heights, sx, sy, _SLOPE_RGBA)]
        return TerrainOutput(
            origin=np.array([sx / 2.0, sy / 2.0, centre_z]), geometries=geometries
        )


@dataclass(kw_only=True)
class FootballTurfTerrainCfg(SubTerrainCfg):
    """Uneven grass with a short turf lip and a bank reachable at any spawn yaw."""

    def function(self, difficulty, spec, rng):
        sx, sy = self.size
        _, _, xs, ys = _grid(sx, sy, 0.2)
        radius = np.hypot(xs - sx/2, ys - sy/2)
        # A turf shelf keeps the stance level through reset jitter. Crossing
        # its perimeter gives a real vertical face, independent of mesh spacing.
        half = rng.uniform(1.55, 1.85)
        lip = _lerp((0.025, 0.09), difficulty)
        body = spec.body("terrain")
        green = (0.30, 0.52, 0.19, 1.0)
        shelf = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=(half, half, lip/2), pos=(sx/2, sy/2, lip/2),
                              rgba=green)
        # Continuous bank around the start, with a rough face on both sides.
        run = rng.uniform(1.5, 2.1)
        angle = np.arctan2(ys - sy/2, xs - sx/2)
        phase = rng.uniform(0, 2*math.pi)
        crest = rng.uniform(6.2, 7.2) + 0.8*np.sin(angle + phase) + 0.6*np.cos(2*angle - phase)
        grade = math.tan(math.radians(_lerp((4.0, 12.0), difficulty)))
        bank = grade * np.maximum(run - np.abs(radius - crest), 0.0)
        bump = _lerp((0.012, 0.04), difficulty) * _smooth_noise(rng, xs.shape, 2)
        hummock = _lerp((0.025, 0.065), difficulty) * _smooth_noise(rng, xs.shape, 6)
        heights = (bank + bump + hummock) * _away_mask(xs, ys, sx, sy, 2*half + 0.6)
        ground = _add_hfield(spec, body, heights, sx, sy, green)
        ground.geom.rgba = green
        return TerrainOutput(origin=np.array([sx/2, sy/2, lip]), geometries=[
            ground, TerrainGeometry(geom=shelf, color=green),
        ])
