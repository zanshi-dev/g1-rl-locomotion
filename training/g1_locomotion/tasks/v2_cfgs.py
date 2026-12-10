"""BaselineV2 and AMP environment configurations."""

from isaaclab.envs import mdp as core
from isaaclab.managers import (
    CurriculumTermCfg, EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg,
)
from isaaclab.utils import configclass

from g1_locomotion.assets.g1_explicit import G1_EXPLICIT_V2_CFG
from g1_locomotion.contracts import AMP_KEY_BODIES, COMMAND_MAX_V2, POLICY_JOINT_NAMES
from g1_locomotion.mdp import curriculums, events, observations
from g1_locomotion.mdp.observations import CriticCfg, EstimatorGtCfg, PolicyCfg

from .rough_env_cfg import CommandsCfg, CurriculumCfg, EventsCfg, LocomotionV2SceneCfg, RewardsCfg, RoughEnvCfg


@configclass
class CriticV2Cfg(CriticCfg):
    domain_randomization = ObservationTermCfg(func=observations.dr_parameters_v2)


@configclass
class ObservationsV2Cfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticV2Cfg = CriticV2Cfg()
    estimator_gt: EstimatorGtCfg = EstimatorGtCfg()


@configclass
class EventsV2Cfg(EventsCfg):
    randomize_armature = EventTermCfg(
        func=events.randomize_armature, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.85, 1.35)},
    )


@configclass
class CurriculumsV2Cfg(CurriculumCfg):
    cmd_level_xy = CurriculumTermCfg(func=curriculums.cmd_level_xy_v2, params={"command_name": "base_velocity"})
    cmd_level_yaw = CurriculumTermCfg(func=curriculums.cmd_level_yaw_v2, params={"command_name": "base_velocity"})


@configclass
class CommandsV2Cfg(CommandsCfg):
    base_velocity = CommandsCfg.base_velocity.replace(
        limit_ranges=curriculums.CurriculumVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_MAX_V2[0], lin_vel_y=COMMAND_MAX_V2[1], ang_vel_z=COMMAND_MAX_V2[2],
        ),
    )


@configclass
class RewardsV2Cfg(RewardsCfg):
    track_ang_vel_z = RewardsCfg.track_ang_vel_z.replace(
        weight=1.25, params={**RewardsCfg.track_ang_vel_z.params, "std": 0.70},
    )
    joint_deviation_hip_roll_yaw = RewardsCfg.joint_deviation_hip_roll_yaw.replace(weight=-0.25)
    joint_deviation_waists = RewardsCfg.joint_deviation_waists.replace(weight=-0.25)


@configclass
class RoughBaselineV2EnvCfg(RoughEnvCfg):
    scene: LocomotionV2SceneCfg = LocomotionV2SceneCfg(
        num_envs=4096, env_spacing=2.5, robot=G1_EXPLICIT_V2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    )
    commands: CommandsV2Cfg = CommandsV2Cfg()
    observations: ObservationsV2Cfg = ObservationsV2Cfg()
    events: EventsV2Cfg = EventsV2Cfg()
    rewards: RewardsV2Cfg = RewardsV2Cfg()
    curriculum: CurriculumsV2Cfg = CurriculumsV2Cfg()


@configclass
class LocomotionAmpV2SceneCfg(LocomotionV2SceneCfg):
    left_foot_scan = None
    right_foot_scan = None


@configclass
class AmpObsCfg(ObservationGroupCfg):
    concatenate_terms = True
    enable_corruption = False
    amp_state = ObservationTermCfg(
        func=observations.amp_state_77,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(POLICY_JOINT_NAMES), preserve_order=True),
            "key_body_cfg": SceneEntityCfg("robot", body_names=list(AMP_KEY_BODIES), preserve_order=True),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )


@configclass
class AmpObservationsV2Cfg(ObservationsV2Cfg):
    amp: AmpObsCfg = AmpObsCfg()


@configclass
class RewardsAmpV2Cfg(RewardsV2Cfg):
    gait = None
    feet_clearance = None
    joint_deviation_arms = None

    # 减轻骨盆高度与倾斜正则，给慢跑起伏和前倾留出空间。
    base_height = RewardsV2Cfg.base_height.replace(weight=-1.0)
    base_linear_velocity = RewardTermCfg(func=core.lin_vel_z_l2, weight=-1.0)
    upright = RewardsV2Cfg.upright.replace(weight=-2.5)
    joint_deviation_hip_roll_yaw = RewardsV2Cfg.joint_deviation_hip_roll_yaw.replace(weight=-0.1)
    joint_deviation_waists = RewardsV2Cfg.joint_deviation_waists.replace(weight=-0.1)
    joint_acc = RewardTermCfg(func=core.joint_acc_l2, weight=-2.5e-7)


@configclass
class RoughAmpV2EnvCfg(RoughBaselineV2EnvCfg):
    scene: LocomotionAmpV2SceneCfg = LocomotionAmpV2SceneCfg(
        num_envs=4096, env_spacing=2.5, robot=G1_EXPLICIT_V2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    )
    observations: AmpObservationsV2Cfg = AmpObservationsV2Cfg()
    rewards: RewardsAmpV2Cfg = RewardsAmpV2Cfg()


@configclass
class RoughAmpDebugV2EnvCfg(RoughAmpV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
