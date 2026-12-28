"""Blind wheeled-quadruped training with staged speed and terrain difficulty.

Stock PPO/MLP, unchanged 360-value actor / 414-value critic contracts. Physical
contact matches the evaluation robot.

Speed changes: the actor observes the RAW request, a step when it jumps, as the
evaluator and the robot's driver send it. Tracking rewards and the critic use a
bounded-acceleration/jerk reference built from that request
(``xterra_loco/velocity_reference.py``), so the policy is paid for answering a
sudden request with a gradual ramp of its own, and for holding the speed once
there. deploy.yaml stays schema 2; the deployed controller needs no reference.

Wheels alone top out near 3.1 m/s on the evaluator's contact. A dash lane
trains the scored run directly (from rest to the cap, held), and the sprint
stage asks for more than the wheels give so the legs can add speed. Skating
(push strokes on in-line wheels) was tried and removed: it gave almost no
forward traction (arXiv 2603.18408).
"""

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.envs.mdp import dr
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxRandomSpreadTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)

from xterra_loco.mjlab.terrains import (
    BoxJumpRampsTerrainCfg,
    BoxLedgesTerrainCfg,
    HfDropPlatformTerrainCfg,
    HfGrassTerrainCfg,
    HfOutdoorCourseTerrainCfg,
    HfPotholesTerrainCfg,
    HfRoughPatchesTerrainCfg,
    HfRoughSlopeTerrainCfg,
    SurfacePatchworkTerrainCfg,
)
from xterra_loco.mjlab.terrains.mixed_ground_terrain import FootballTurfTerrainCfg
from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
    HIP_NO_LOAD_SPEED,
    KNEE_NO_LOAD_SPEED,
    WHEEL_MAX_SPEED,
    WHEEL_NO_LOAD_SPEED,
)
from xterra_loco.mjlab.tasks.velocity.mdp import contact_nan_guard  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import payload as xp
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    speed_from_performance,
    terrain_levels_survival,
)
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
)

from xterra_loco.velocity_reference import VelocityReferenceCfg
from xterra_loco.mjlab.tasks.velocity.mdp.observations import ElevatedPatternCfg
from xterra_loco.mjlab.tasks.velocity.mdp.observations import (
    generated_commands as raw_request_obs,
)

from .env_cfgs import AXLE_SITES, LEG_ORDER, WHEEL_JOINT_NAMES
from .phase1_env_cfg import dhav1w_phase1_env_cfg

# --- default stance -------------------------------------------------------
_STANCE_HEIGHT_M = 0.44049  # hip 0.0; 0.43844 at +-0.0175, 0.43689 at 0.03

_EPISODE_LENGTH_S = 20.0
"""Long enough for a bounded transition followed by settled cruising."""

# --- speed ----------------------------------------------------------------
_SPEED_START_MPS = 0.5
_SPEED_MAX_MPS = 5.0
"""Highest the cap may reach, not a promised speed. Wheels alone stop at 3.44 m/s,
so anything above needs the legs. ``speed_from_performance`` keeps the working cap
at the fastest speed the fleet survives."""
_SPEED_REVERSE_MPS = 2.0
FIELD_SPEED_CEILING_MPS = 6.0
_PLAY_SPEED_MPS = 3.0
_COMMAND_HOLD_S = (8.0, 12.0)
"""Hold each request long enough to certify a settled velocity plateau."""
_STOP_COMMAND_FRAC = 0.2
"""Stop requests train controlled braking through the same reference generator."""

# --- legs at speed --------------------------------------------------------
_WHEEL_TOP_SPEED_MPS = 3.44
_LEGS_FROM_MPS = 2.5
"""Commands from here up to the wheels' top speed fade in the leg behaviour."""
_DASH_FRAC = 0.1
"""Share of episodes that are the scored 100 m run: rest -> cap, held."""
_IMPRATIO = 100.0
"""The evaluator XML's impratio. Training ran at 10, so friction (wheel slip,
top speed, braking) was stiffer at scoring than in training."""
_NOMINAL_SURFACE_FRAC = 0.3
"""Chance that a dry env gets exactly the evaluator's wheel contact
(surfaces.NOMINAL); wet envs never do, so the realised share is about 27%."""

# --- joint limits ---------------------------------------------------------
_LEG_JOINT_PATTERNS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
_LEG_SPEED_LIMITS = {
    ".*_hip_joint": HIP_NO_LOAD_SPEED,
    ".*_thigh_joint": HIP_NO_LOAD_SPEED,
    ".*_calf_joint": KNEE_NO_LOAD_SPEED,
}
"""No-load speeds, rad/s: 19.03 hip and thigh, 9.52 knee. Charged from 85%."""
_WHEEL_SOFT_RATIO = 0.975
"""Wheels are charged above 39 of their 40 rad/s, so going faster cannot come
from the ground spinning them past their limit."""

# --- yaw and lateral commands -----------------------------------------------
_YAW_MAX_RADPS = 1.5
_TURN_STD = (0.15, 0.5)
"""Std range of the yaw tracking kernel (lateral uses its own, wider 0.25-0.6)."""
_FORWARD_ONLY_FRAC = 0.1
_PROBE_FRAC = 0.15
"""Share of envs commanded above the cap on one axis, so the policy meets
speeds the wheels alone cannot reach."""

# --- disturbances ---------------------------------------------------------
_PAYLOAD_KG = (9.0, 11.0)
"""A loaded episode carries about 10 kg, not exactly 10."""
_PAYLOAD_EMPTY_FRAC = 0.25
"""One episode in four runs unloaded (team decision, 2026-11-22; 0.0 from 11 Nov until then).
The leaderboard runs without the load, and two of three checkpoints trained with the load in
every episode crept forward at 0.10-0.16 m/s when told to stand unloaded
(2026-11-22_policy_defects_probe)."""
_COM_XY_M = (-0.07, 0.07)
_COM_Z_M = (0.0, 0.14)
"""COM shift of the whole robot from the load, as the task states it."""
_COM_FULL_AT_CAP_MPS = 2.0
_PAYLOAD_MAX_OFFSET_M = (0.3, 0.3, 0.5)
_STRAP_TIMECONST_S = (0.02, 0.06)
_TRUNK_ALPHA = (-0.0735, 0.0735)
"""Trunk mass within about 1 kg of nominal."""
_TRUNK_COM_M = (-0.02, 0.02)

# --- falls ----------------------------------------------------------------
_FALL_TILT_DEG = 70.0
"""Hardware safety limit: this tilt ends the run."""

_FALL_PENALTY_WEIGHT = -200.0
"""Cost of one fall. Rewards are multiplied by the 0.02 s step, so this is -4,
about one whole episode's reward. ``train.py --fall_penalty`` overrides it; at
-1000 the fleet fell less by iteration 150 but tracked speed worse.
"""

# --- surfaces -------------------------------------------------------------
# Each env draws a point on the grass-to-marble scale in `terrains/surfaces.py`.
_WET_MARBLE_FRAC = 0.1
"""Share of envs on wet marble, the lowest grip (0.15-0.3)."""
_GRASS_COLUMN_S = (0.0, 0.15)
"""Scale range on the grass column, which always stays grass."""

# --- terrain --------------------------------------------------------------
_DROP_M = 0.5
"""Drop height at the top difficulty; the task only asks for ~10 cm obstacles."""

_OBSTACLE_M = (0.06, 0.12)
"""Height band at the top difficulty. Row 0 is 20% of this."""

_SLOPE_DEG = 25.0
_SLOPE_TAN = math.tan(math.radians(_SLOPE_DEG))  # 0.46631

_TILE_M = 24.0
"""Sub-terrain tile edge.

The binding number is the promotion bar, not the crossing time:
`terrain_levels_vel` promotes on `distance > terrain_generator.size[0] / 2`, so
24 m tiles put the bar at 12 m = 3.0 s at 4 m/s (8 m tiles put it at 1.0 s,
where promotion measured displacement rather than skill and every column
ratcheted to the same level). Cost is geometry: 20 x 14 tiles of 24 m is a
480 x 336 m grid = heightfield cells at `horizontal_scale` 0.2.

`num_rows` stays 20: cutting it would renumber the ladder and make converged
levels non-comparable, and the level is what `_champion_spawn_level` reads to
place the next run's spawn.
"""

_RUNWAY_MPS = 9.0
_BORDER_M = _RUNWAY_MPS * _EPISODE_LENGTH_S + 5.0
"""Flat ground around the tile grid, 185 m: a robot that starts on an edge tile and
holds ``_RUNWAY_MPS`` for a whole episode is still on ground when it ends.

The field stage used 1 m, which stopped a robot 11.4 m from an edge tile's centre;
the grass column (62% of robots) is an edge column, and in agile_v1 one episode end
in four was a robot leaving the grid (1.1-1.4 per iteration against ~3 time-outs).
The border is four boxes, so its width costs no heightfield cells. Its top is z = 0
and the tiles ease to z = 0 at their edges (measured step: under 8 mm along the edge,
35 mm at worst). Grip comes from the wheel, so it is the robot's own surface without
the relief."""

_HIGHSPEED_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(_TILE_M, _TILE_M),
    border_width=_BORDER_M,
    num_rows=20,
    # Inert under `curriculum=True`: `TerrainGenerator` sets
    # `_num_cols = len(sub_terrains)` in curriculum mode — one column per
    # sub-terrain, 14 here — so the grid is 20 x 14, not 20 x 10. `proportion`
    # still governs which column an env spawns into.
    num_cols=10,
    curriculum=True,
    # Start with small roughness/edges, retaining a nominal-ground population.
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # First, because envs are handed out by column in this order and the
        # viewer opens on env 0.
        "rough_patches": HfRoughPatchesTerrainCfg(proportion=0.16),
        "outdoor_course": HfOutdoorCourseTerrainCfg(proportion=0.11),
        "grass": HfGrassTerrainCfg(proportion=0.06),
        # Patches from grass to wet marble, each with its own grip, rolling
        # resistance and softness, so surface changes arrive without warning.
        "surface_patchwork": SurfacePatchworkTerrainCfg(proportion=0.06),
        # Bumps and small holes up to 12 cm deep.
        "potholes": HfPotholesTerrainCfg(proportion=0.06),
        # Sharp box ledges of 2-15 cm, up and down.
        "ledges": BoxLedgesTerrainCfg(proportion=0.07),
        # 5-20 deg hills and pits with bumps and potholes on their faces.
        "rough_slope": HfRoughSlopeTerrainCfg(proportion=0.04),
        # horizontal_scale 0.2 everywhere is the measured MJ_MAXCONPAIR overflow
        # bound.
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.04,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        # Real boxes, because a 10 cm step is taller than the 8.6 cm wheel radius
        # and a heightfield would soften it into a ramp.
        "obstacles": BoxRandomSpreadTerrainCfg(
            proportion=0.05,
            num_boxes=40,
            box_width_range=(0.15, 0.6),
            box_length_range=(0.3, 3.0),
            box_height_range=_OBSTACLE_M,
            platform_width=3.0,
            border_width=0.0,
        ),
        "jump_ramps": BoxJumpRampsTerrainCfg(proportion=0.03),
        # 25 deg on both slope columns, under the mu = 0.6 rolling cone
        # (atan(0.6) = 31 deg).
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.02,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.02,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
        "drop": HfDropPlatformTerrainCfg(
            proportion=0.03,
            drop_height=_DROP_M,
            min_drop=0.02,
            platform_size=3.0,
            horizontal_scale=0.2,
        ),
        # The only perfectly flat ground, for pure top-speed running.
        "flat": BoxFlatTerrainCfg(proportion=0.25),
    },
)


def _tune_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """Fit phase1's rewards to high speed, rough ground and the task's priorities."""
    R = RewardTermCfg
    rewards = cfg.rewards

    # ---- no reward may flatten out below the speed ceiling ----
    # Tracking stays wide enough to pull at speed; progress must not pay for
    # overrunning a slow command.
    for name, std_max in (("track_lin_vel_x", 1.2), ("track_avg_lin_vel_xy", 0.8)):
        rewards[name].params = {**rewards[name].params, "std_max": std_max}

    # ---- lateral and yaw tracking that pays for partial effort ----
    # At std 0.1-0.25, a 1.0 command answered with 0 paid exp(-16): nothing, so
    # the policy never found out that turning or side-stepping a little helps.
    rewards["track_ang_vel_z"].params = {
        **rewards["track_ang_vel_z"].params,
        "std_min": _TURN_STD[0],
        "std_max": _TURN_STD[1],
    }
    rewards["track_ang_vel_z"].weight = 1.5
    # Sideways motion needs unloaded recovery strokes on fixed wheel axles.
    # Keep useful partial lateral tracking competitive with the lift costs.
    rewards["track_lin_vel_y"].weight = 1.5
    rewards["track_lin_vel_y"].params = {
        **rewards["track_lin_vel_y"].params, "std_min": 0.25, "std_max": 0.6,
    }
    rewards["track_lin_vel_y_lin"].weight = 0.75
    rewards["track_lin_vel_y_lin"].params["scale"] = 1.5
    rewards["track_ang_vel_z_lin"] = R(
        func=xr.track_ang_vel_z_lin,
        weight=0.3,
        params={"command_name": "twist", "scale": 2.0},
    )

    # ---- stay inside the joints' angle and speed limits ----
    legs = SceneEntityCfg("robot", joint_names=_LEG_JOINT_PATTERNS)
    rewards["joint_pos_limits"] = R(
        func=mjlab_mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": legs}
    )
    rewards["joint_vel_limits"] = R(
        func=xr.joint_vel_limits_soft,
        weight=-1.0,
        params={"limits": _LEG_SPEED_LIMITS, "soft_ratio": 0.85},
    )
    rewards["wheel_speed_limit"] = R(
        func=xr.joint_vel_limits_soft,
        weight=-1.0,
        params={
            "limits": {".*_wheel_joint": WHEEL_MAX_SPEED},
            "soft_ratio": _WHEEL_SOFT_RATIO,
        },
    )
    rewards["track_lin_vel_x_lin"].params = {
        **rewards["track_lin_vel_x_lin"].params,
        "scale": _SPEED_MAX_MPS + 1.0,
    }
    rewards["directional_progress"].params = {
        **rewards["directional_progress"].params,
        "max_progress_rate": _SPEED_MAX_MPS,
        "max_command_ratio": 1.0,
    }

    # ---- measure posture against the ground, not the world ----
    # World z charged a robot on a 4 m hill for a 4 m height error, and -5.0 of
    # that taught it to avoid hills.
    rewards["base_height"].params = {
        **rewards["base_height"].params,
        "height_sensor_name": "base_height_scan",
        "max_error": 0.3,
    }

    # ---- let the body move when the ground demands it ----
    rewards["lin_vel_z"].weight = -1.0
    rewards["lin_vel_z"].params = {"max_vel": 1.0}
    rewards["wheel_air_dwell"].params = {
        **rewards["wheel_air_dwell"].params,
        "stall_relax": 0.8,
        "stall_relax_hold": 0.3,
    }

    # ---- never self-collide ----
    rewards["self_collision"] = R(
        func=mjlab_mdp.self_collision_cost,
        weight=-5.0,
        params={"sensor_name": "self_collision", "force_threshold": 1.0},
    )

    # ---- keep the centre of mass over the wheels ----
    # A short look-ahead so that steady running at top speed costs nothing:
    # 0.04 s stays silent up to about 5.6 m/s.
    rewards["com_over_wheels"] = R(
        func=xr.com_outside_support_polygon,
        weight=-20.0,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "alpha": 0.04,
            "max_distance": 0.3,
            "payload_name": xp.PAYLOAD_ENTITY,
        },
    )

    # ---- drive on the wheels, efficiently ----
    rewards["wheel_rolling"] = R(
        func=xr.wheel_roll_quality,
        weight=0.5,
        params={
            "command_name": "twist",
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
        },
    )
    rewards["mechanical_power"] = R(func=xr.mechanical_power_pos, weight=-2e-4)

    # ---- keep the load steady ----
    rewards["payload_shake"] = R(func=xp.payload_shake, weight=-0.2)

    # Precision at the feasible reference, with mild comfort costs in supported
    # motion. Recovery and in-flight dynamics keep their full control authority.
    rewards["track_lin_vel_x_tight"] = R(
        func=xr.track_lin_vel_x_exp, weight=1.0,
        params={"command_name": "twist", "std": 0.3},
    )
    transition = {"command_name": "twist", "sensor_name": "wheels_ground_contact"}
    # The policy sees a step request but is charged for accelerating unlike
    # the smooth reference: lunging at a new request (the balance loss seen on
    # hard speed changes) costs here as well as in tracking, where running
    # ahead of the ramp is tracking error too.
    rewards["reference_acceleration"] = R(
        func=xr.reference_acceleration_cost, weight=-0.25, params=transition.copy())
    rewards["base_jerk"] = R(
        func=xr.base_jerk_cost, weight=-0.02, params=transition.copy())
    rewards["wheel_action_saturation"] = R(
        func=xr.action_saturation_l2_term, weight=-0.001,
        params={"action_term_names": tuple(f"Vel_{leg}" for leg in LEG_ORDER),
                "threshold": 9.0, "max_excess": 10.0},
    )

    # Leg-motion penalties ease as the command nears the wheels' range, to the
    # floors the submitted policy (final.pt) trained with. Lift charges stay
    # at 20%: no skating, so wheels should stay down at speed.
    for name, floor in (
        ("joint_pos_penalty", 0.2),
        ("joint_deviation_hip", 0.3),
        ("action_rate", 0.5),
        ("smoothness", 0.5),
        ("wheel_air_dwell", 0.2),
        ("wheel_contact_cycles", 0.2),
        ("mechanical_power", 0.5),
    ):
        term = rewards[name]
        rewards[name] = R(
            func=xr.faded_above_speed,
            weight=term.weight,
            params={
                **term.params,
                "term_func": term.func,
                "fade_command": "twist",
                "fade_start": _LEGS_FROM_MPS,
                "fade_end": _WHEEL_TOP_SPEED_MPS,
                "fade_floor": floor,
            },
        )

    # ---- get over what stops the robot ----
    # The policy is blind, so it can only react once it is blocked: it feels the
    # hit and the lost speed through joints and IMU. These pay for lifting then.
    # Together they stay well below what driving pays, so stalling never wins.
    rewards["stalled"] = R(
        func=xr.stalled, weight=-0.5, params={"command_name": "twist"}
    )
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    rewards["lift_wheels_when_stalled"] = R(
        func=gpr.feet_clearance_when_stalled,
        weight=0.5,
        params={
            "sensor_name": "wheels_ground_contact",
            "height_sensor_name": "foot_height_scan",
            "asset_cfg": axles,
            "command_name": "twist",
            "projected_velocity_frac": 0.25,
            "projected_velocity_min": 0.05,
            "baseline_clearance": DHAV1W_WHEEL_RADIUS + 0.02,
        },
    )
    rewards["lift_blocked_wheel"] = R(
        func=gpr.lift_limb_on_face_contact,
        weight=0.25,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": axles,
            "command_name": "twist",
            "projected_velocity_frac": 0.25,
            "projected_velocity_min": 0.05,
        },
    )
    rewards["lift_body_when_stalled"] = R(
        func=gpr.body_lift_when_stalled,
        weight=0.5,
        params={"command_name": "twist"},
    )


def _add_sensors(cfg: ManagerBasedRlEnvCfg) -> None:
    """Sensors the rewards need. Training only: the actor never sees them."""
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        TerrainHeightSensorCfg(
            name="base_height_scan",
            frame=(ObjRef(type="body", name="base", entity="robot"),),
            pattern=ElevatedPatternCfg(GridPatternCfg(size=(0.4, 0.3), resolution=0.1), origin_height=1.0),
            ray_alignment="yaw",
            max_distance=3.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
            reduction="mean",
        ),
        TerrainHeightSensorCfg(
            name="foot_height_scan",
            frame=tuple(
                ObjRef(type="site", name=site, entity="robot") for site in AXLE_SITES
            ),
            pattern=ElevatedPatternCfg(RingPatternCfg.single_ring(radius=0.04, num_samples=4), origin_height=0.5),
            ray_alignment="yaw",
            max_distance=1.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )


def dhav1w_phase1_highspeed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """phase1's recipe with the speed ceiling, terrain and stance opened up."""
    cfg = dhav1w_phase1_env_cfg(play=play)
    cfg.episode_length_s = _EPISODE_LENGTH_S

    _add_sensors(cfg)
    _tune_rewards(cfg)

    # ---- default stance ----
    # Hip abduction is inherited from `dhav1w_constants.INIT_STATE` (0.0 on all
    # four), so only the pose command's nominal is set here — otherwise every
    # standing policy is charged a height error it cannot pay off.
    pose_cmd = cfg.commands["base_pose"]
    assert isinstance(pose_cmd, UniformBasePoseCommandCfg)
    pose_cmd.default_height = _STANCE_HEIGHT_M

    # ---- divergence guard above the command-box corner ----
    term = cfg.terminations.get("bad_root_state")
    if term is not None:
        term.params = {**term.params, "max_lin_vel": 12.0}

    # ---- falls ----
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation,
        params={"limit_angle": math.radians(_FALL_TILT_DEG)},
    )
    cfg.rewards["fall_penalty"] = RewardTermCfg(
        func=xr.fell, weight=_FALL_PENALTY_WEIGHT
    )

    # ---- no single step may wreck the critic ----
    # Cap each ordinary term's weighted rate at 10/s (= 0.2 per 50 Hz
    # step). A fall remains a separate -4 event, not an ordinary rate cap.
    for name, term in list(cfg.rewards.items()):
        if name == "fall_penalty" or term.weight == 0:
            continue
        cfg.rewards[name] = RewardTermCfg(
            func=xr.capped_term, weight=term.weight,
            params={**term.params, "capped_func": term.func,
                    "cap": 10.0 / abs(term.weight)},
        )

    # ---- the load ----
    # Added in play too, so that a policy is watched carrying what it trained with.
    # Dict order matters: the load is placed after the robot has been reset.
    cfg.scene.entities[xp.PAYLOAD_ENTITY] = xp.payload_entity_cfg()
    cfg.scene.spec_fn = xp.add_payload_mount
    cfg.events["payload"] = EventTermCfg(
        func=xp.randomize_payload,
        mode="reset",
        params={
            "mass_kg": _PAYLOAD_KG,
            "empty_frac": _PAYLOAD_EMPTY_FRAC,
            "empty_mass_kg": 0.5,
            "com_shift_xy_m": _COM_XY_M,
            "com_shift_z_m": _COM_Z_M,
            "max_offset_m": _PAYLOAD_MAX_OFFSET_M,
            "strap_timeconst_s": _STRAP_TIMECONST_S,
            "strap_dampratio": 0.7,
            "shift_ramp_cap_mps": (_SPEED_START_MPS, _COM_FULL_AT_CAP_MPS),
            "shift_ramp_start": 0.25,
        },
    )
    cfg.events["payload_on_robot"] = EventTermCfg(
        func=xp.reset_payload_on_robot, mode="reset"
    )

    # ---- terrain ----
    generator = copy.deepcopy(_HIGHSPEED_TERRAIN_CFG)
    if play:
        generator.num_rows = 5
        generator.num_cols = 5
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = generator
    # Row 0 is phase1's from-scratch default; `terrain_levels_vel` promotes a
    # fresh policy up within a few hundred iterations. Set this to 2 when
    # warm-starting, to skip ground a driving policy already holds.
    cfg.scene.terrain.max_init_terrain_level = (
        generator.num_rows - 1 if play else 0
    )

    cfg.sim.mujoco.impratio = _IMPRATIO
    twist = cfg.commands["twist"]
    twist.reference = VelocityReferenceCfg()
    twist.nominal_base_height = _STANCE_HEIGHT_M
    # The actor sees the raw request; the critic keeps mjlab's
    # generated_commands, which returns the reference the rewards score.
    cfg.observations["actor"].terms["command"].func = raw_request_obs
    # Cover all trunk collision primitives with the same ground-contact rule.
    for sensor in cfg.scene.sensors:
        if sensor.name == "trunk_ground_touch":
            sensor.primary.pattern = ("trunk.*collision",)
        if sensor.name == "wheels_ground_contact":
            sensor.global_frame = True

    if play:
        twist = cfg.commands["twist"]
        twist.ranges.lin_vel_x = (_PLAY_SPEED_MPS, _PLAY_SPEED_MPS)
        return cfg

    from mjlab.managers.recorder_manager import RecorderTermCfg
    from xterra_loco.mjlab.rl.ppo import EpisodeEndRecorder

    cfg.recorders["episode_end"] = RecorderTermCfg(func=EpisodeEndRecorder)
    cfg.metrics["invalid_progress_sample"] = MetricsTermCfg(func=xr.invalid_progress_sample)
    # ---- the command envelope's starting box ----
    # lin_vel_x is owned by the `speed_levels` curriculum; this only sets the
    # starting value.
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-_SPEED_START_MPS, _SPEED_START_MPS)
    # Each change makes the robot speed up or brake.
    twist.resampling_time_range = _COMMAND_HOLD_S
    twist.rel_standing_envs = _STOP_COMMAND_FRAC
    # Yaw is commanded directly, as the evaluator does. Heading envs turned half
    # of all yaw commands into a decaying chase of a heading error.
    twist.heading_command = False
    twist.ranges.heading = None
    twist.ranges.ang_vel_z = (-_YAW_MAX_RADPS, _YAW_MAX_RADPS)
    twist.rel_forward_envs = _FORWARD_ONLY_FRAC
    twist.rel_probe_envs = _PROBE_FRAC
    twist.rel_lowspeed_envs = 0.15
    twist.rel_atcap_envs = 0.25
    twist.rel_dash_envs = _DASH_FRAC

    # ---- speed curriculum ----
    cfg.curriculum["speed_levels"].func = speed_from_performance
    cfg.curriculum["speed_levels"].params = {
        "command_name": "twist",
        "x_start": _SPEED_START_MPS,
        "x_max": _SPEED_MAX_MPS,
        "x_reverse": _SPEED_REVERSE_MPS,
    }
    cfg.curriculum["terrain_levels"].func = terrain_levels_survival

    # ---- trunk: build tolerance only, now that the load is a body of its own ----
    trunk = cfg.events["base_inertia"]
    cfg.events["base_inertia"] = dataclasses.replace(
        trunk,
        mode="reset",
        interval_range_s=None,
        is_global_time=False,
        params={
            **trunk.params,
            "alpha_range": _TRUNK_ALPHA,
            "t1_range": _TRUNK_COM_M,
            "t2_range": _TRUNK_COM_M,
            "t3_range": _TRUNK_COM_M,
            "fixed_zero": False,
        },
    )

    # Short force pulses respect load mass and generate an off-COM torque.
    # This event owns trunk xfrc_applied; quiet episodes remain in the mix.
    cfg.events.pop("push_robot", None)
    cfg.events["trunk_impulse"] = EventTermCfg(
        func=xdr.foot_impulse, mode="step",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                # The spec push is 250 N for 0.1 s, sideways. Draw 50-100% of
                # the peak for 0.08-0.12 s, mostly across the body, so most
                # pushes are near the spec rather than a uniform 0-250 N.
                "max_force_n": 250.0, "duration_s": (0.08, 0.12),
                "cooldown_s": (4.0, 8.0), "horizontal_only": True,
                "body_point_offset": (0.0, 0.0, 0.10), "quiet_fraction": 0.25,
                "ramp_cap_mps": (0.5, 2.5), "min_force_frac": 0.5,
                "lateral_frac": 0.8},
    )

    # ---- ground surfaces, replacing the 0.04-1.5 wheel friction range ----
    cfg.events.pop("foot_friction", None)
    cfg.events["surface"] = EventTermCfg(
        func=xdr.surface_spectrum,
        mode="reset",
        params={
            "wet_frac": _WET_MARBLE_FRAC,
            "nominal_frac": _NOMINAL_SURFACE_FRAC,
            "terrain_s_range": {"grass": _GRASS_COLUMN_S},
            "wheel_geoms": SceneEntityCfg(
                "robot",
                geom_names=tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER),
            ),
            "wheel_joints": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
        },
    )

    return cfg


def configure_training_stage(cfg: ManagerBasedRlEnvCfg, stage: str) -> None:
    """Ready-to-run ablations; all retain the 360/414 observation contract."""
    if stage not in ("rolling", "robust", "field", "sprint", "stride", "sprint_dr", "polish", "polish_dr", "agile"):
        raise ValueError(f"unknown training stage: {stage}")
    if stage == "robust":
        return
    generator = cfg.scene.terrain.terrain_generator
    if stage in ("sprint", "stride", "sprint_dr"):
        _configure_sprint(cfg)
        if stage == "stride":
            _configure_stride(cfg)
        if stage == "sprint_dr":
            # Sprint on robots like the realistic evaluation's: sprint alone trains with
            # full-strength motors, and only polish_dr_check gained realistic robustness.
            _add_battery(cfg)
            _configure_polish_dr(cfg)
        return
    if stage in ("polish", "polish_dr", "agile"):
        configure_training_stage(cfg, "field")
        _configure_polish(cfg)
        if stage != "polish":
            _configure_polish_dr(cfg)
        if stage == "agile":
            _configure_agile(cfg)
        return
    if stage == "field":
        # Match the dash surfaces while reserving separate columns for disturbances.
        generator.sub_terrains = {
            "grass": FootballTurfTerrainCfg(proportion=0.62),
            "marble": BoxFlatTerrainCfg(proportion=0.08),
            "rough_grass": HfRoughPatchesTerrainCfg(proportion=0.10),
            "rough_slope": HfRoughSlopeTerrainCfg(proportion=0.07),
            "ledges": BoxLedgesTerrainCfg(proportion=0.04),
            "drop": HfDropPlatformTerrainCfg(proportion=0.04, min_drop=0.02, drop_height=0.15),
            "potholes": HfPotholesTerrainCfg(proportion=0.03),
            "surface_patchwork": SurfacePatchworkTerrainCfg(proportion=0.02),
        }
        # Safety net only: with the ``_BORDER_M`` border nothing under 9 m/s reaches it.
        cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
            func=mjlab_mdp.out_of_terrain_bounds, params={"margin": 1.6}, time_out=True,
        )
        cfg.events["surface"].params.update(
            terrain_s_range={"marble": (1.0, 1.0)},
            football_columns=("grass", "rough_grass", "rough_slope", "ledges", "drop", "potholes"),
        )
        _add_battery(cfg)
        cfg.rewards["dash_drift"] = RewardTermCfg(func=xr.DashDrift, weight=-0.3)
        cfg.commands["twist"].rel_dash_envs = 0.35
        _configure_fast_stage(cfg)
        return
    generator.sub_terrains = {"flat": BoxFlatTerrainCfg(proportion=1.0)}
    generator.num_rows = 2
    cfg.scene.terrain.max_init_terrain_level = 0
    surface = cfg.events["surface"].params
    surface.update(nominal_frac=1.0, wet_frac=0.0, terrain_s_range={})
    pose = cfg.commands["base_pose"]
    pose.ranges.height = pose.ranges.pitch = pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0
    payload = cfg.events["payload"].params
    payload["com_shift_xy_m"] = (0.0, 0.0)
    payload["com_shift_z_m"] = (0.0, 0.0)
    twist = cfg.commands["twist"]
    twist.rel_forward_envs = 0.5
    twist.rel_probe_envs = 0.05
    cfg.events["trunk_impulse"].params["max_force_n"] = 125.0
    cfg.events["trunk_impulse"].params["quiet_fraction"] = 0.5


def _add_battery(cfg: ManagerBasedRlEnvCfg) -> None:
    """Pack voltage of 86-100% at rest, sagging up to 4% under load."""
    cfg.events["battery_voltage"] = EventTermCfg(
        func=xdr.BatteryVoltage, mode="step",
        params={"rest_ratio": (0.86, 1.0), "max_sag": 0.04},
    )


def add_bench_leg_motors(cfg: ManagerBasedRlEnvCfg, fraction: float) -> None:
    """A share of the robots trains on the measured leg motor curve (``train.py --bench_motor_fraction``).

    The official curve gives a knee 7.7 N.m at 8.6 rad/s; the bench measured 43.5 (2026-11-21). The
    hardware dash runs on the real motors and the hidden simulation evaluation on the official curve,
    so the policy has to work on both: each episode a robot gets one or the other. Braking on the
    measured curve is the driving curve mirrored (team decision, 2026-11-29). ``torque_headroom`` reads
    each robot against its own curve. The official constants and deploy.yaml stay as they are.
    """
    from mjlab.actuator.dc_actuator import DcMotorActuatorCfg

    from xterra_loco.mjlab.tasks.velocity.mdp import bench_motor

    robot = cfg.scene.entities["robot"]
    motors = tuple(bench_motor.BenchDcMotorCfg(**{f.name: getattr(a, f.name) for f in dataclasses.fields(a)})
                   if type(a) is DcMotorActuatorCfg and "wheel" not in a.target_names_expr[0] else a
                   for a in robot.articulation.actuators)
    robot.articulation = dataclasses.replace(robot.articulation, actuators=motors)
    cfg.events["bench_leg_motors"] = EventTermCfg(func=bench_motor.bench_leg_motors, mode="reset",
                                                  params={"fraction": fraction})


def add_wheel_top_speed(cfg: ManagerBasedRlEnvCfg, low: float, high: float, fall_steps: int) -> None:
    """Wheels that really reach ``low`` to ``high`` rad/s, lowered there from the official 40 over
    ``fall_steps`` environment steps (train.py --wheel_top_speed; organizers' hardware change of
    2026-12-03: 33 to 35). The wheel-speed charge keeps its line at 39 rad/s: the wheel no longer gets there."""
    cfg.events["wheel_top_speed"] = EventTermCfg(
        func=xdr.wheel_top_speed, mode="reset",
        params={"top_speed_range": (low, high), "fall_steps": fall_steps,
                "wheel_joints": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)})


def add_ramps(cfg: ManagerBasedRlEnvCfg, fraction: float) -> None:
    """Put ``fraction`` of the robots on smooth pyramid slopes of 15-25 deg (train.py --ramp_fraction).

    The organizers' summary of 2026-12-01 scores a 15 deg slope and a 25 deg slope with grip 0.6:
    standing, climbing, side-stepping and turning. The field world's only slopes are the rough-slope
    tiles: 5-20 deg by terrain level, with bumps and potholes, for 7% of the robots.

    Robots still start on a flat platform, because a level start on a tilted face would put the
    uphill wheels in the ground. They reach the faces by driving, so the stops trained on a face are
    the ones that follow a move, not the stand at the start of an episode.
    """
    generator = cfg.scene.terrain.terrain_generator
    others = sum(t.proportion for t in generator.sub_terrains.values())
    generator.sub_terrains["ramp"] = HfRoughSlopeTerrainCfg(
        proportion=others * fraction / (1.0 - fraction), slope_deg_range=(15.0, 25.0), platform_width=2.0,
        bump_range=(0.0, 0.0), pothole_count_range=(0.0, 0.0),
    )
    # Turf grip and a share on the evaluator's contact, as on the rough slope. Damp turf under
    # tan(25 deg) = 0.47 cannot hold the steepest rows; that is about one ramp episode in twelve.
    surface = cfg.events["surface"].params
    surface["football_columns"] = (*surface.get("football_columns", ()), "ramp")
    # A warm start restores the levels of the columns its checkpoint has. The new column keeps this
    # spread over all rows, so every slope from 15 to 25 deg is met from the first iteration.
    cfg.scene.terrain.max_init_terrain_level = generator.num_rows - 1


def add_constraint_costs(cfg: ManagerBasedRlEnvCfg) -> None:
    """Leg-joint costs for N-P3O (``train.py --constraints np3o``), on top of any stage.

    The rewards stay as they are, so a run differs from its baseline only by the
    constraint. Joint speed counts from 0.95 of no-load, a margin under the hard limit;
    torque counts only demand past the DC curve, so running on the curve is allowed.
    Each cost has a budget in ``NP3O.cost_limits``.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp import costs

    from mjlab.actuator.dc_actuator import DcMotorActuatorCfg

    robot = cfg.scene.entities["robot"]
    motors = tuple(costs.MeasuredDcMotorCfg(**{f.name: getattr(a, f.name) for f in dataclasses.fields(a)})
                   if type(a) is DcMotorActuatorCfg else a for a in robot.articulation.actuators)
    robot.articulation = dataclasses.replace(robot.articulation, actuators=motors)
    legs = SceneEntityCfg("robot", joint_names=_LEG_JOINT_PATTERNS)
    cfg.metrics["leg_torque_near_limit"] = MetricsTermCfg(func=costs.torque_near_limit,
                                                         params={"asset_cfg": legs}, per_substep=True)
    for name, func, params in (
        ("joint_pos", costs.joint_pos_violation, {}),
        ("joint_vel", costs.joint_vel_violation, {"ratio": 0.95}),
        ("torque", costs.torque_demand_excess, {}),
    ):
        cfg.metrics[f"cost_{name}"] = MetricsTermCfg(func=func, params={"asset_cfg": legs, **params},
                                                     per_substep=name == "torque")


def _configure_fast_stage(cfg: ManagerBasedRlEnvCfg) -> None:
    """Settings the field and sprint stages share: self-contact ends an episode
    (the FR and RR wheels can hit each other) and the speed ceiling rises to
    ``FIELD_SPEED_CEILING_MPS``."""
    cfg.terminations["self_contact"] = TerminationTermCfg(
        func=mjlab_mdp.illegal_contact,
        params={"sensor_name": "self_collision", "force_threshold": 1.0},
    )
    cfg.rewards["fall_penalty"].params["term_names"] = ("fell_over", "base_contact", "self_contact")
    # Off by default; switched on per experiment with train.py --reward_weight axle_clearance=W.
    cfg.rewards["axle_clearance"] = RewardTermCfg(
        func=xr.capped_term, weight=0.0, params={"capped_func": xr.axle_clearance, "cap": 1.0}
    )
    cfg.curriculum["speed_levels"].params["x_max"] = FIELD_SPEED_CEILING_MPS
    cfg.rewards["directional_progress"].params["max_progress_rate"] = FIELD_SPEED_CEILING_MPS
    cfg.rewards["track_lin_vel_x_lin"].params["scale"] = FIELD_SPEED_CEILING_MPS + 1.0


_SPRINT_MPS = (3.5, 8.0)
"""Sprint requests: from just above what the wheels alone reach (~3.1-3.4 m/s)
to past the ~7 m/s the leaderboard shows. field_v1 model_1300 reached 4.06 m/s
at a 6 m/s request and its gait broke at 7 (3.70 m/s), a request it had never
seen; a wide range keeps requests just above the current top speed in the mix
and makes the policy saturate cleanly on requests it cannot meet."""
_SPRINT_HOLD_S = (4.0, 10.0)
"""The reference needs about 3.5 s to ramp 0 -> 8 m/s at 2.5 m/s^2, so the old
2-5 s segments ended before top speed was ever held."""
_SPRINT_LINEAR_PAY = (3.0, 4.0)
"""(weight, scale) of ``track_lin_vel_x_lin`` in the sprint stage: 0.75 per m/s
of forward error at any distance from the request. The stock 0.3 / 7 paid 0.04
per m/s, less than the leg-motion penalties a longer stroke costs, and the exp
kernels (std <= 1.2) are flat 2 m/s below the request."""


def _configure_sprint(cfg: ManagerBasedRlEnvCfg) -> None:
    """Can the legs add speed on top of the wheels? Isolated from obstacles.

    Half the episodes start from rest and are asked for 3.5-8 m/s, above what
    the wheels alone deliver, so the only way to earn the speed reward is with
    the legs. The request then changes every 4-10 s like a joystick (new sprint
    speed, easing to 1-3 m/s, or a full stop, with small steering), so the
    stroke is learned together with speeding up, slowing down and braking. Body speed over a grounded wheel is its rim speed plus how fast
    the leg sweeps it backward under the body; the stroke then has to recover
    the wheel forward in the air. Two rewards shape that, gated so they pay
    only at sprint commands and real speed:

    * ``sprint_sweep``: grounded axles moving backward relative to the body
      (``skate_push``), scaled by the share of the request achieved.
    * ``sprint_lift``: each wheel landing scored by how long it was up
      (``skate_swing``): below 0.08 s is chatter and costs, 0.2 s pays fully.

    The leg-motion penalties fade fully at these commands. Joint angle and
    speed limits, the wheel speed limit, self-contact and the falls stay on.
    Terrain is flat ground, marble and football turf, so a stroke that works
    carries over to the field.
    """
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=0.45),
        "marble": BoxFlatTerrainCfg(proportion=0.20),
        "grass": FootballTurfTerrainCfg(proportion=0.35),
    }
    cfg.events["surface"].params.update(
        terrain_s_range={"marble": (1.0, 1.0)}, football_columns=("grass",),
    )
    pose = cfg.commands["base_pose"]
    pose.ranges.height = pose.ranges.pitch = pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0
    cfg.commands["twist"].rel_dash_envs = 0.15
    _configure_fast_stage(cfg)
    _add_sprint_lane(cfg, 0.5)
    cfg.rewards.setdefault("dash_drift", RewardTermCfg(func=xr.DashDrift, weight=0.0))
    # Leg penalties: nearly gone at sprint commands, except limits and collisions.
    # action_rate and smoothness grow with (stroke amplitude x frequency)^2 and were
    # field_v1's two largest costs (-0.45 and -0.49 per s at a 0.6 m/s leg sweep).
    for name, floor in (("wheel_air_dwell", 0.0), ("wheel_contact_cycles", 0.0),
                        ("action_rate", 0.1), ("smoothness", 0.1),
                        ("joint_pos_penalty", 0.1), ("joint_deviation_hip", 0.2),
                        ("mechanical_power", 0.3)):
        cfg.rewards[name].params["fade_floor"] = floor
    # Landings are part of a running gait; keep a quarter of the impact costs.
    for name in ("soft_landing", "ground_reaction_force_moving"):
        cfg.rewards[name].weight *= 0.25
    _add_sprint_rewards(cfg)


def _add_sprint_lane(cfg: ManagerBasedRlEnvCfg, share: float) -> None:
    """Sprint commands up to 8 m/s, the 8 m/s ceiling, and the linear speed pay."""
    twist = cfg.commands["twist"]
    twist.rel_sprint_envs = share
    twist.sprint_range = _SPRINT_MPS
    twist.sprint_hold_s = _SPRINT_HOLD_S
    # The ceiling follows the sprint range (it also sets deploy.yaml's forward range).
    cfg.curriculum["speed_levels"].params["x_max"] = _SPRINT_MPS[1]
    cfg.rewards["directional_progress"].params["max_progress_rate"] = _SPRINT_MPS[1]
    linear = cfg.rewards["track_lin_vel_x_lin"]
    linear.weight, linear.params["scale"] = _SPRINT_LINEAR_PAY
    cfg.metrics["forward_tracking_outside_support"] = MetricsTermCfg(
        func=xr.forward_tracking_outside_support, params={"scale": linear.params["scale"], "command_name": "twist"}
    )


_SPRINT_GATE = {"command_name": "twist", "gate_start": 3.3, "gate_end": 3.8,
                "speed_start": 2.6, "speed_end": 3.0}
"""When the sprint-only rewards apply: a sprint request and real speed (``rewards._speed_gate``)."""


def _add_sprint_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """Leg sweep and lift rewards, paid only at sprint commands and real speed."""
    gate = _SPRINT_GATE
    cfg.rewards["sprint_sweep"] = RewardTermCfg(
        func=xr.skate_push, weight=1.0,
        params={**gate, "sensor_name": "wheels_ground_contact",
                "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES)},
    )
    cfg.rewards["sprint_lift"] = RewardTermCfg(
        func=xr.skate_swing, weight=0.05,
        params={**gate, "sensor_name": "wheels_ground_contact", "per_event": True},
    )


_STRIDE_WHEEL_RADPS = 43.0
"""Wheel speed the stride stage starts charging at. The motor still drives up to its
45 rad/s no-load speed; 40 rad/s is only where a free wheel settles."""


def _configure_stride(cfg: ManagerBasedRlEnvCfg) -> None:
    """Sprint, with the wheel-overspeed charge moved from 39 to 43 rad/s.

    Body speed over a grounded wheel is its rim speed plus the backward leg sweep.
    sprint_v2 model_1998 stops at about 6.1 m/s because the pay for more speed
    (about 1.6 per m/s) is cancelled there by two charges that rise steeply: knee
    speed and wheels turning faster than 39 rad/s (measured in
    analysis/experiments/2026-11-17_speed_barrier). The second is ours, not the
    motor's: its torque reaches zero at 45 rad/s. Charging from 43 rad/s lets the
    rim reach about 3.7 m/s instead of 3.35, and keeps a margin below no-load speed,
    where the ground would drive the motor as a brake.
    """
    cfg.rewards["wheel_speed_limit"].params.update(
        limits={".*_wheel_joint": WHEEL_NO_LOAD_SPEED},
        soft_ratio=_STRIDE_WHEEL_RADPS / WHEEL_NO_LOAD_SPEED,
    )


_POLISH_FLOORS = (("action_rate", 0.25), ("smoothness", 0.25), ("joint_pos_penalty", 0.15),
                  ("joint_deviation_hip", 0.25), ("mechanical_power", 0.4),
                  ("wheel_air_dwell", 0.1), ("wheel_contact_cycles", 0.1))
"""Leg-penalty floors at speed: halfway between sprint (0.1/0) and field (0.5/0.2)."""


def _configure_polish(cfg: ManagerBasedRlEnvCfg) -> None:
    """Make sprint_v2's fast gait fit for the real robot (start from its model_1600).

    sprint_v2 reached 5.3-5.6 m/s, but with 2.0-2.2 body-weight impacts, 17-27 deg of
    pitch in a speed step, joint position limits hit 1-3% of the time, self-contacts
    of 0.3-0.4 per iteration and lane drift, all on flat ground without obstacles.
    This stage runs on the field world (turf, obstacles, battery sag, the lane-drift
    penalty) and keeps the sprint lane and its linear speed pay, so speed is still
    worth earning. The leg-motion and landing penalties sprint cut come halfway back,
    and joint limits and self-collision cost twice as much.
    """
    pose = cfg.commands["base_pose"]
    pose.ranges.height = pose.ranges.pitch = pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0          # model_1600 never saw pose commands
    cfg.commands["twist"].rel_dash_envs = 0.25
    _add_sprint_lane(cfg, 0.35)
    _add_sprint_rewards(cfg)
    for name, floor in _POLISH_FLOORS:
        cfg.rewards[name].params["fade_floor"] = floor
    for name in ("soft_landing", "ground_reaction_force_moving"):
        cfg.rewards[name].weight *= 0.5
    for name in ("joint_pos_limits", "self_collision"):
        cfg.rewards[name].weight *= 2.0


def _configure_polish_dr(cfg: ManagerBasedRlEnvCfg) -> None:
    """Polish on robots and turf like the ones eval_realworld found costly.

    polish_check kept model_1600's speed, but leg torque stayed saturated 16% of the
    time with realistic motors: training never saw a weak motor, gain error, wheel
    latency or slow turf, and nothing paid for torque margin. Ranges cover the
    realistic eval's guesses (strength 0.85-1.0, kp/kd +-15%, 10-25 ms, rolling
    0.004-0.010, wheel drag 0.25-0.40, leg friction 0.3-0.6) with some room either side.
    """
    battery = cfg.events["battery_voltage"].params
    battery["strength_range"] = (0.85, 1.05)
    cfg.events["pd_gain_error"] = EventTermCfg(
        func=dr.pd_gains, mode="reset",
        # Wheel kd stays <= 0.5 * 1.15 = 0.575, under the organizers' 1.5 cap.
        params={"kp_range": (0.85, 1.15), "kd_range": (0.85, 1.15)},
    )
    cfg.events["leg_joint_friction"] = EventTermCfg(
        func=dr.joint_friction, mode="reset",
        params={"ranges": (0.2, 0.6), "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINT_PATTERNS)},
    )
    cfg.events["surface"].params["turf_overrides"] = {"rolling": (0.002, 0.010), "drag": (0.2, 0.4)}
    # Command latency on every joint: legs 5-25 ms (was 5-20), wheels 0-20 ms (was none).
    robot = cfg.scene.entities["robot"]
    lags = {".*_wheel_joint": (0, 4)}
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(
        dataclasses.replace(a, delay_min_lag=lags.get(a.target_names_expr[0], (1, 5))[0],
                            delay_max_lag=lags.get(a.target_names_expr[0], (1, 5))[1])
        for a in robot.articulation.actuators))
    # -0.5: at -0.2 it was ~6% of action_rate on model_1600 (3-iteration launch check).
    cfg.rewards["torque_headroom"] = RewardTermCfg(
        func=xr.torque_headroom, weight=-0.5,
        params={"threshold": 0.85, "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINT_PATTERNS)},
    )


_AGILE_LANES = (0.30, 0.15, 0.30)
"""Episode shares of the sprint, dash and omni lanes in the agile stage (polish: 0.35, 0.25, 0).
The remaining quarter keeps the free command box."""


def _configure_agile(cfg: ManagerBasedRlEnvCfg) -> None:
    """polish_dr, plus what the 2026-11-22 defect probe found missing.

    Measured on three checkpoints (analysis/experiments/2026-11-22_policy_defects_probe):

    * A pure sideways or turn-on-the-spot request was answered by standing still, and a
      sideways part of a mixed request was ignored. Such requests were almost never
      sampled, and their tracking pay was collected for free whenever vy = 0 was asked.
      Fix: the omni lane, linear sideways and yaw pay that rises from the first cm/s, and
      a small pay per step under a sideways or turn request (fixed wheel axles cannot roll
      sideways).
    * The robots ran with the track 0.10-0.20 m narrower than the default 0.395 m (hips
      turned in 0.13-0.40 rad), the wheels up to 0.2 m behind their default place, and
      10-28 deg of pitch at low speed and in a speed step; after a stop they stood in
      that narrow stance. The stance charges were worth 1-7% of the reward and faded
      with speed. Fix: ``wheel_placement``, ``hip_speed`` and twice the orientation charge.
    * Added 2026-11-29: both long runs of this stage drifted, from about iteration 300, into
      rolling at 1-3 m/s with the rear legs folded and the body 9-11 cm low
      (analysis/experiments/2026-11-29_rear_crouch_probe). ``wheel_placement`` priced the
      wheels fore-aft and sideways only; it now also charges a folded leg under load.
    """
    twist = cfg.commands["twist"]
    twist.rel_sprint_envs, twist.rel_dash_envs, twist.rel_omni_envs = _AGILE_LANES
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    hips = SceneEntityCfg("robot", joint_names=(".*_hip_joint",))
    for name, func, weight, params in (
        # The stroke allowance opens over the same request band as the leg penalties fade.
        ("wheel_placement", xr.wheel_placement, -2.0,
         {"asset_cfg": axles, "sprint_from": _LEGS_FROM_MPS, "sprint_full": _WHEEL_TOP_SPEED_MPS,
          "sensor_name": "wheels_ground_contact"}),   # also charges a folded leg under load (the rear crouch)
        ("hip_speed", xr.hip_speed, -0.05, {"asset_cfg": hips}),
        # 0.15 per landing: at 0.05 a turn-on-the-spot request was answered by twisting the
        # hips and standing (agile_yaw_check). The 10-per-second cap pays two wheels that
        # land in the same step as 1.33 landings.
        ("side_step", xr.side_step, 0.15, {"sensor_name": "wheels_ground_contact"}),
    ):
        cfg.rewards[name] = RewardTermCfg(
            func=xr.capped_term, weight=weight,
            params={**params, "command_name": "twist", "capped_func": func, "cap": 10.0 / abs(weight)},
        )
    # Off by default; switched on per experiment with train.py --reward_weight NAME=W
    # (docs/research/2026-11-25-speed-stability-guide.md, steps 2b and 2c).
    cfg.rewards["sprint_pair"] = RewardTermCfg(
        func=xr.pair_support, weight=0.0, params={**_SPRINT_GATE, "sensor_name": "wheels_ground_contact"})
    cfg.rewards["swing_height"] = RewardTermCfg(
        func=xr.swing_height_excess, weight=0.0, params={**_SPRINT_GATE, "height_sensor_name": "foot_height_scan"})
    # Off by default (2026-11-30): charge on the sideways speed and yaw rate a robot keeps on average
    # against the request; --reward_param mean_tracking.vx_scale=0.5 adds the forward axis.
    cfg.rewards["mean_tracking"] = RewardTermCfg(func=xr.mean_tracking_error, weight=0.0, params={"command_name": "twist"})
    # Off by default (2026-12-01, team decision): the per-step sideways and yaw wobble under a forward
    # request, and extra pay for speed between 4.5 and 6.5 m/s that a request of 4.5 m/s or less cannot earn.
    cfg.rewards["forward_wobble"] = RewardTermCfg(func=xr.forward_wobble, weight=0.0, params={"command_name": "twist"})
    cfg.rewards["fast_pay"] = RewardTermCfg(
        func=xr.fast_speed_pay, weight=0.0, params={"command_name": "twist", "speed_from": 4.5, "speed_to": 6.5})
    # Off by default (2026-12-03, team decision): the per-step speed on every axis whose request is zero.
    cfg.rewards["unasked_motion"] = RewardTermCfg(func=xr.unasked_motion, weight=0.0, params={"command_name": "twist"})
    # Off by default (2026-12-13): power drawn above a budget, after the organizers reported power cuts.
    cfg.rewards["power_over_budget"] = RewardTermCfg(func=xr.power_over_budget, weight=0.0, params={"budget_w": 800.0})
    # The old linear terms paid the first 0.1 m/s of a 0.5 m/s side-step 0.05 per second
    # (weight 0.75 over 1.5 m/s) and yaw 0.15 per rad/s (0.3 over 2.0 rad/s).
    cfg.rewards["track_lin_vel_y_lin"].weight = 2.0
    cfg.rewards["track_lin_vel_y_lin"].params["scale"] = 0.75
    cfg.rewards["track_ang_vel_z_lin"].weight = 2.0
    cfg.rewards["track_ang_vel_z_lin"].params["scale"] = 1.5
    # A wheel in the air is nearly free under a full sideways or turn request (was half price,
    # and a 1 rad/s turn counted as half a request).
    cfg.rewards["wheel_air_dwell"].params.update(relax_max=0.9, vy_ref=0.5, wz_ref=1.0)
    orientation = cfg.rewards["flat_orientation"]
    orientation.weight *= 2.0
    orientation.params["cap"] = 10.0 / abs(orientation.weight)
