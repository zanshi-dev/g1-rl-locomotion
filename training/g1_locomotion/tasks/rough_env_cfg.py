"""Isaac Lab v2.3 manager-based G1 locomotion environment."""

import math

import numpy as np
import trimesh
import isaaclab.sim as sim
import isaaclab.terrains as terrain
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp as core
from isaaclab.managers import (
    CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import PatternBaseCfg
from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from g1_locomotion.assets.g1_explicit import G1_EXPLICIT_CFG
from g1_locomotion.contracts import ACTION_SCALE, COMMAND_START, POLICY_JOINT_NAMES
from g1_locomotion.mdp import curriculums, events, observations, rewards, terminations
from g1_locomotion.mdp.observations import ObservationsCfg


def graded_roughness(difficulty, cfg):
    amplitude = 0.01 + 0.05 * difficulty
    return random_uniform_terrain(difficulty, cfg.replace(noise_range=(-amplitude, amplitude)))


def pyramid_ramp(difficulty, cfg):
    length, width = cfg.size
    half_platform = cfg.platform_width / 2.0
    cx, cy = length / 2.0, width / 2.0
    border = cfg.border_width
    run = min(cx, cy) - half_platform - border
    if run <= 0.0:
        raise ValueError("Ramp platform and border must fit inside the tile")
    low, high = cfg.slope_range
    z = (low + difficulty * (high - low)) * run * (-1.0 if cfg.inverted else 1.0)

    def rectangle(x0, y0, x1, y1, height):
        return [(x0, y0, height), (x1, y0, height), (x1, y1, height), (x0, y1, height)]

    # 三个矩形环构成平边、四面斜坡和平顶。最短坡面用 rise/run 控制倾角。
    vertices = (
        rectangle(0.0, 0.0, length, width, 0.0)
        + rectangle(border, border, length - border, width - border, 0.0)
        + rectangle(cx - half_platform, cy - half_platform, cx + half_platform, cy + half_platform, z)
    )
    faces = []
    for ring in (0, 4):
        for side in range(4):
            a, b = ring + side, ring + (side + 1) % 4
            faces.extend(((a, b, b + 4), (a, b + 4, a + 4)))
    faces.extend(((8, 9, 10), (8, 10, 11)))
    return [trimesh.Trimesh(vertices=vertices, faces=faces, process=False)], np.array((cx, cy, z))


@configclass
class PyramidRampTerrainCfg(SubTerrainBaseCfg):
    function = pyramid_ramp
    slope_range: tuple[float, float] = (0.0, math.tan(math.radians(18.0)))
    platform_width: float = 2.0
    border_width: float = 0.25
    inverted: bool = False


_STAIRS = dict(step_height_range=(0.03, 0.14), step_width=0.31, platform_width=2.0, border_width=0.5)

MIXED_TERRAIN = terrain.TerrainGeneratorCfg(
    # 20 列可保留四大地形类别的占比，地块数由 400 减半到 200。
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20,
    horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75,
    difficulty_range=(0.0, 1.0), curriculum=True, use_cache=False,
    sub_terrains={
        "flat": terrain.MeshPlaneTerrainCfg(proportion=0.15),
        "rough": terrain.HfRandomUniformTerrainCfg(
            function=graded_roughness, proportion=0.20, noise_range=(-0.01, 0.01),
            noise_step=0.005, downsampled_scale=0.2, border_width=0.25,
        ),
        "up_slope": PyramidRampTerrainCfg(proportion=0.15),
        "down_slope": PyramidRampTerrainCfg(proportion=0.15, inverted=True),
        "up_stairs": terrain.MeshPyramidStairsTerrainCfg(proportion=0.15, **_STAIRS),
        "down_stairs": terrain.MeshInvertedPyramidStairsTerrainCfg(proportion=0.20, **_STAIRS),
    },
)


def foot_ray(name):
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + name, ray_alignment="world",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
        mesh_prim_paths=["/World/ground"],
    )


def feet_cfg():
    return SceneEntityCfg("robot", body_names=list(observations.FOOT_NAMES), preserve_order=True)


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    terrain = terrain.TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="generator", terrain_generator=MIXED_TERRAIN,
        max_init_terrain_level=0, collision_group=-1,
        physics_material=sim.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0,
        ),
    )
    robot = G1_EXPLICIT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis", ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        pattern_cfg=PatternBaseCfg(func=observations.terrain_scan_pattern),
        mesh_prim_paths=["/World/ground"],
    )
    left_foot_scan = foot_ray(observations.FOOT_NAMES[0])
    right_foot_scan = foot_ray(observations.FOOT_NAMES[1])
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*")
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim.DomeLightCfg(intensity=2000.0))


@configclass
class LocomotionV2SceneCfg(LocomotionSceneCfg):
    def __post_init__(self):
        super().__post_init__()
        # 父类先复制实例字段。v2 采用显式 xy 顺序，v1 保留原有布局。
        self.height_scanner.pattern_cfg = patterns.GridPatternCfg(size=(1.0, 0.8), resolution=0.1, ordering="xy")


@configclass
class CommandsCfg:
    base_velocity = curriculums.CurriculumVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(5.0, 10.0), rel_standing_envs=0.05, heading_command=False,
        ranges=core.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_START[0], lin_vel_y=COMMAND_START[1], ang_vel_z=COMMAND_START[2],
        ),
    )


@configclass
class ActionsCfg:
    JointPositionAction = core.JointPositionActionCfg(
        asset_name="robot", joint_names=list(POLICY_JOINT_NAMES), preserve_order=True,
        scale=ACTION_SCALE, use_default_offset=True,
    )


@configclass
class EventsCfg:
    # PhysX 质量/惯量/CoM 和材质缓冲在 CPU 上，只允许在启动时写入。
    payload = EventTermCfg(func=events.randomize_payload, mode="startup",
                           params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])})
    friction = EventTermCfg(func=events.randomize_friction, mode="startup",
                            params={"asset_cfg": SceneEntityCfg("robot")})
    reset_base = EventTermCfg(func=core.reset_root_state_uniform, mode="reset",
                              params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                                      "velocity_range": {}})
    reset_robot_joints = EventTermCfg(func=core.reset_joints_by_scale, mode="reset",
                                     params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)})
    reset_gains = EventTermCfg(func=events.randomize_pd_gains, mode="reset",
                               params={"asset_cfg": SceneEntityCfg("robot")})
    push = EventTermCfg(func=events.push_velocity, mode="interval", interval_range_s=(6.0, 10.0),
                        params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class RewardsCfg:
    track_lin_vel_xy = RewardTermCfg(func=rewards.track_lin_vel_xy, weight=1.5,
                                     params={"std": 0.5, "command_name": "base_velocity"})
    track_ang_vel_z = RewardTermCfg(func=rewards.track_ang_vel_z, weight=0.75,
                                    params={"std": 0.5, "command_name": "base_velocity"})
    alive = RewardTermCfg(func=core.is_alive, weight=0.15)
    base_height = RewardTermCfg(func=rewards.base_height, weight=-10.0, params={"target_height": 0.78})
    upright = RewardTermCfg(func=rewards.upright_penalty, weight=-5.0)
    gait = RewardTermCfg(func=rewards.gait, weight=0.5,
                         params={"period": 0.8, "duty_factor": 0.55, "command_name": "base_velocity"})
    feet_clearance = RewardTermCfg(func=rewards.feet_clearance, weight=0.5,
                                   params={"asset_cfg": feet_cfg(), "target_height": 0.10, "std": 0.05,
                                           "command_name": "base_velocity"})
    feet_slide = RewardTermCfg(func=rewards.feet_slide, weight=-0.2, params={"asset_cfg": feet_cfg()})
    action_rate = RewardTermCfg(func=core.action_rate_l2, weight=-0.05)
    energy = RewardTermCfg(func=rewards.energy, weight=-2e-5)
    joint_limits = RewardTermCfg(func=core.joint_pos_limits, weight=-5.0)
    joint_deviation_arms = RewardTermCfg(
        func=core.joint_deviation_l1, weight=-0.1,
        params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=[r"(?:left|right)_(?:shoulder_.*|elbow|wrist_.*)_joint"],
        )},
    )
    joint_deviation_waists = RewardTermCfg(
        func=core.joint_deviation_l1, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"waist_.*_joint"])},
    )
    # 保留 hip pitch、膝和踝的抬腿自由度。
    joint_deviation_hip_roll_yaw = RewardTermCfg(
        func=core.joint_deviation_l1, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"(?:left|right)_hip_(?:roll|yaw)_joint"])},
    )
    undesired_contacts = RewardTermCfg(
        func=core.undesired_contacts, weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=[r"(?!(?:left|right)_(?:foot|ankle)(?:_|$)).+"],
        )},
    )


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=core.time_out, time_out=True)
    low_pelvis = TerminationTermCfg(func=terminations.low_pelvis, params={"minimum_height": 0.35})
    excessive_tilt = TerminationTermCfg(func=terminations.excessive_tilt, params={"limit_angle": 1.05})


@configclass
class CurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=curriculums.terrain_levels)
    cmd_level_xy = CurriculumTermCfg(func=curriculums.cmd_level_xy, params={"command_name": "base_velocity"})
    cmd_level_yaw = CurriculumTermCfg(func=curriculums.cmd_level_yaw, params={"command_name": "base_velocity"})


@configclass
class RoughEnvCfg(ManagerBasedRLEnvCfg):
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        # 保留一整帧 RL 的接触历史，捕获任意物理子步的非足部触地。
        self.scene.contact_forces.history_length = self.decimation
        rl_dt = self.sim.dt * self.decimation
        for sensor in (self.scene.height_scanner, self.scene.left_foot_scan, self.scene.right_foot_scan):
            if sensor is not None:
                sensor.update_period = rl_dt
